//go:build windows

package monitor

import (
	"bytes"
	"encoding/binary"
	"log/slog"
	"sort"
	"strings"
	"syscall"
	"unicode/utf16"
	"unsafe"
)

// Windows system source: CPU utilization from the kernel's CPU time
// counters (GetSystemTimes, the same numbers Task Manager's idle
// percentage comes from) and RAM from GlobalMemoryStatusEx. CPU
// temperature is deliberately not attempted: on Windows it needs
// vendor WMI namespaces or an external tool, and the agreed rule is
// "omit where unavailable" rather than adding fragile lookups.
//
// The disk source (windowsDisks) reads every physical drive with three
// read-only, unprivileged ioctls — no elevation, no WMI, no external
// tool. The drive is opened with access=0 (no GENERIC_READ, which
// Windows grants only to elevated processes); the three ioctls below
// are all FILE_ANY_ACCESS and are served by the storage stack
// (stornvme / storahci) to any process that can open the device:
//
//   - IOCTL_STORAGE_QUERY_PROPERTY / StorageDeviceProperty -> the
//     STORAGE_DEVICE_DESCRIPTOR, whose BusType field gives the
//     interface family (NVMe vs SATA) and whose offsets carry the
//     vendor/product/serial strings;
//   - IOCTL_STORAGE_QUERY_PROPERTY / StorageDeviceTemperatureProperty
//     -> a STORAGE_TEMPERATURE_DATA_DESCRIPTOR with the current
//     temperature in °C (this is the read-only path the Windows
//     Storage settings UI uses; it works for both NVMe and SATA);
//   - IOCTL_DISK_PERFORMANCE -> cumulative read/write byte counters
//     (the data perfmon shows as "Disk Read Bytes/sec"), delta'd for
//     throughput.
//
// A drive that cannot be opened or whose sensor the stack does not
// expose is still listed, with the unreadable fields omitted.

var (
	modKernel32     = syscall.NewLazyDLL("kernel32.dll")
	procGetSysTimes = modKernel32.NewProc("GetSystemTimes")
	procGlobalMem   = modKernel32.NewProc("GlobalMemoryStatusEx")
	procQueryDosDev = modKernel32.NewProc("QueryDosDeviceW")
)

var (
	modAdvapi32          = syscall.NewLazyDLL("advapi32.dll")
	procRegOpenKeyExW    = modAdvapi32.NewProc("RegOpenKeyExW")
	procRegQueryValueExW = modAdvapi32.NewProc("RegQueryValueExW")
	procRegCloseKey      = modAdvapi32.NewProc("RegCloseKey")
)

// Registry handles and access masks for the CPU model lookup.
const (
	hKeyLocalMachine = 0x80000002 // HKEY_LOCAL_MACHINE
	regKeyRead       = 0x20019    // KEY_READ
)

// memoryStatusEx mirrors MEMORYSTATUSEX.
type memoryStatusEx struct {
	Length                                           uint32
	MemoryLoad                                       uint32
	TotalPhys, AvailPhys                             uint64
	TotalPageFile, AvailPageFile                     uint64
	TotalVirtual, AvailVirtual, AvailExtendedVirtual uint64
}

// windowsSys holds the previous CPU time snapshot (utilization is a
// delta between samples).
type windowsSys struct {
	log      *slog.Logger
	warnedIO bool

	prevIdle, prevKernel, prevUser uint64
	hasCPU                         bool

	// The processor model never changes while the process runs, so it
	// is read from the registry once and cached.
	cpuName     string
	cpuNameDone bool
}

func newSystemSource(log *slog.Logger) sysSource {
	return &windowsSys{log: log}
}

func (s *windowsSys) name() string { return "windows-sys" }

func (s *windowsSys) sample() (*CPUSample, *RAMSample) {
	return s.cpu(), s.ram()
}

// ftToU64 converts a FILETIME (100ns ticks since 1601) to a uint64.
// Only deltas between two values are ever used, so the epoch offset
// is irrelevant.
func ftToU64(ft syscall.Filetime) uint64 {
	return uint64(ft.HighDateTime)<<32 | uint64(ft.LowDateTime)
}

// cpu computes overall utilization from GetSystemTimes deltas. The
// kernel time includes idle time, so busy = (kernel-idle) + user.
func (s *windowsSys) cpu() *CPUSample {
	var idle, kernel, user syscall.Filetime
	r, _, _ := procGetSysTimes.Call(
		uintptr(unsafe.Pointer(&idle)),
		uintptr(unsafe.Pointer(&kernel)),
		uintptr(unsafe.Pointer(&user)),
	)
	if r == 0 {
		return nil
	}
	i, k, u := ftToU64(idle), ftToU64(kernel), ftToU64(user)
	defer func() { s.prevIdle, s.prevKernel, s.prevUser, s.hasCPU = i, k, u, true }()
	if !s.hasCPU {
		return nil // first sample only stores the baseline
	}
	dIdle, dKernel, dUser := i-s.prevIdle, k-s.prevKernel, u-s.prevUser
	dBusy := dKernel - dIdle + dUser
	dTotal := dKernel + dUser
	if dTotal == 0 {
		return nil
	}
	if !s.cpuNameDone {
		s.cpuName = windowsCPUName()
		s.cpuNameDone = true
	}
	return &CPUSample{
		Name:    s.cpuName,
		UtilPct: f64ptr(100 * float64(dBusy) / float64(dTotal)),
	}
}

// windowsCPUName reads the processor model string from the registry
// (HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0\ProcessorNameString).
// It is called once and cached by the caller; an empty string on any
// failure simply omits the field.
func windowsCPUName() string {
	sub, err := syscall.UTF16PtrFromString(`HARDWARE\DESCRIPTION\System\CentralProcessor\0`)
	if err != nil {
		return ""
	}
	var h syscall.Handle
	r, _, _ := procRegOpenKeyExW.Call(
		uintptr(hKeyLocalMachine),
		uintptr(unsafe.Pointer(sub)),
		0,
		uintptr(regKeyRead),
		uintptr(unsafe.Pointer(&h)),
	)
	if r != 0 {
		return ""
	}
	defer procRegCloseKey.Call(uintptr(h))

	value, err := syscall.UTF16PtrFromString("ProcessorNameString")
	if err != nil {
		return ""
	}
	var buf [256]uint16 // REG_SZ; processor names fit comfortably
	var size uint32 = uint32(unsafe.Sizeof(buf))
	var vtype uint32
	r, _, _ = procRegQueryValueExW.Call(
		uintptr(h),
		uintptr(unsafe.Pointer(value)),
		0,
		uintptr(unsafe.Pointer(&vtype)),
		uintptr(unsafe.Pointer(&buf[0])),
		uintptr(unsafe.Pointer(&size)),
	)
	if r != 0 {
		return ""
	}
	n := 0
	for n < len(buf) && buf[n] != 0 {
		n++
	}
	return strings.TrimRight(syscall.UTF16ToString(buf[:n]), " ")
}

// ram reports physical memory and the page file (swap). The page
// file totals are what the OS commits, the closest Windows
// equivalent of Linux swap.
func (s *windowsSys) ram() *RAMSample {
	var ms memoryStatusEx
	ms.Length = uint32(unsafe.Sizeof(ms))
	r, _, _ := procGlobalMem.Call(uintptr(unsafe.Pointer(&ms)))
	if r == 0 {
		return nil
	}
	return &RAMSample{
		UsedMiB:      u64ptr((ms.TotalPhys - ms.AvailPhys) / (1 << 20)),
		TotalMiB:     u64ptr(ms.TotalPhys / (1 << 20)),
		SwapUsedMiB:  u64ptr((ms.TotalPageFile - ms.AvailPageFile) / (1 << 20)),
		SwapTotalMiB: u64ptr(ms.TotalPageFile / (1 << 20)),
	}
}

// IOCTL codes. CTL_CODE(DeviceType, Function, Method, Access) is
// (DeviceType<<16) | (Access<<14) | (Method<<12) | (Function<<2). All
// three are METHOD_BUFFERED with FILE_ANY_ACCESS, so they are served to
// any process that can open the device — including one without
// elevation, as long as the handle is opened with access=0.
const (
	// ioctlStorageQueryProperty is CTL_CODE(IOCTL_STORAGE_BASE=0x2d,
	// 0x0500, METHOD_BUFFERED, FILE_ANY_ACCESS).
	ioctlStorageQueryProperty = 0x002d1400
	// ioctlDiskPerformance is CTL_CODE(IOCTL_DISK_BASE=7, 8,
	// METHOD_BUFFERED, FILE_ANY_ACCESS).
	ioctlDiskPerformance = (7 << 16) | (8 << 2)
)

// STORAGE_QUERY_TYPE / STORAGE_PROPERTY_ID values used here.
const (
	propertyStandardQuery       = 0  // STORAGE_QUERY_TYPE: PropertyStandardQuery
	propertyIdStorageDevice     = 0  // STORAGE_DEVICE_DESCRIPTOR (bus type + identity)
	propertyIdDeviceTemperature = 52 // STORAGE_TEMPERATURE_DATA_DESCRIPTOR
)

// STORAGE_BUS_TYPE values that map onto the disk kind.
const (
	busTypeAta  = 3  // BusTypeAta (parallel ATA)
	busTypeSata = 11 // BusTypeSata
	busTypeNvme = 17 // BusTypeNvme
)

// storageDeviceDescriptor mirrors the fixed part of
// STORAGE_DEVICE_DESCRIPTOR (ntddstor.h); the vendor/product/serial
// strings live at the byte offsets the struct carries, appended after
// it in the returned buffer.
type storageDeviceDescriptor struct {
	Version            uint32
	Size               uint32
	DeviceType         uint8
	DeviceTypeModifier uint8
	RemovableMedia     uint8
	CommandQueueing    uint8
	VendorIdOffset     uint32
	ProductIdOffset    uint32
	ProductRevisionOff uint32
	SerialNumberOffset uint32
	BusType            uint32
	RawPropertiesOff   uint32
	RawPropertiesLen   uint32
}

// storageTemperatureDescriptor mirrors STORAGE_TEMPERATURE_DATA_DESCRIPTOR
// (winioctl.h). The STORAGE_TEMPERATURE_INFO array starts at offset 24;
// only the first sensor's Temperature (signed °C) is read here.
type storageTemperatureDescriptor struct {
	Version             uint32
	Size                uint32
	CriticalTemperature int16
	WarningTemperature  int16
	InfoCount           uint16
	Reserved0           [2]uint8
	Reserved1           [2]uint32
	// TemperatureInfo[] follows at offset 24; the first entry's
	// Temperature (int16, °C) sits at offset 24+2.
}

// temperatureInfoOffset is where the first STORAGE_TEMPERATURE_INFO's
// Temperature field lives: descriptor header (24) + Index (uint16).
const temperatureInfoOffset = 24 + 2

// diskPerformance mirrors DISK_PERFORMANCE (ntdddisk.h).
type diskPerformance struct {
	BytesRead, BytesWritten       int64
	ReadTime, WriteTime, IdleTime int64
	ReadCount, WriteCount         uint32
	QueueDepth, SplitCount        uint32
	QueryTime                     int64
	StorageDeviceNumber           uint32
	StorageManagerName            [16]uint16
}

// propertyQuery mirrors STORAGE_PROPERTY_QUERY. The C struct is
// {PropertyId, QueryType, AdditionalParameters[1]} padded to 12 bytes;
// the additional parameters are unused by the standard queries here.
type propertyQuery struct {
	PropertyId uint32
	QueryType  uint32
	Additional [4]byte
}

// windowsDisks is the Windows disk source. It keeps its own previous
// per-drive IO counters (throughput is a delta), independent of the
// CPU/RAM source.
type windowsDisks struct {
	log    *slog.Logger
	warned bool
	prev   map[string][2]int64 // PhysicalDriveN -> {read, written}
}

func newDiskSource(log *slog.Logger) diskSource {
	return &windowsDisks{log: log, prev: map[string][2]int64{}}
}

func (n *windowsDisks) name() string { return "windows-disks" }

func (n *windowsDisks) sample() []DiskSample {
	names := n.physicalDrives()
	out := make([]DiskSample, 0, len(names))
	for _, name := range names {
		out = append(out, n.sampleDrive(name))
	}
	return out
}

// sampleDrive reports one physical drive: its kind (from the bus type),
// its temperature and its read/write throughput. Every read is a
// FILE_ANY_ACCESS ioctl on an access=0 handle, so none of it needs
// elevation; a field the stack does not expose is simply omitted.
func (n *windowsDisks) sampleDrive(name string) DiskSample {
	s := DiskSample{Name: name, Kind: DiskKindUnknown}
	h, err := syscall.CreateFile(syscall.StringToUTF16Ptr(`\\.\`+name), 0,
		syscall.FILE_SHARE_READ|syscall.FILE_SHARE_WRITE, nil,
		syscall.OPEN_EXISTING, syscall.FILE_ATTRIBUTE_NORMAL, 0)
	if err != nil {
		n.warnDriveOnce(name, err)
		return s
	}
	defer syscall.Close(h)

	n.queryKind(h, &s)
	n.queryTemp(h, &s)
	n.queryThroughput(name, h, &s)
	return s
}

// storageQuery issues IOCTL_STORAGE_QUERY_PROPERTY with a standard query
// for the given property id and returns the raw output buffer.
func (n *windowsDisks) storageQuery(h syscall.Handle, propertyId uint32, outLen int) ([]byte, error) {
	q := propertyQuery{PropertyId: propertyId, QueryType: propertyStandardQuery}
	buf := make([]byte, outLen)
	var returned uint32
	err := syscall.DeviceIoControl(h, ioctlStorageQueryProperty,
		(*byte)(unsafe.Pointer(&q)), uint32(unsafe.Sizeof(q)),
		&buf[0], uint32(len(buf)), &returned, nil)
	return buf, err
}

// queryKind fills the disk kind from the STORAGE_DEVICE_DESCRIPTOR bus
// type. A failed query leaves the kind "unknown".
func (n *windowsDisks) queryKind(h syscall.Handle, s *DiskSample) {
	buf, err := n.storageQuery(h, propertyIdStorageDevice, 4096)
	if err != nil {
		return
	}
	if len(buf) < 40 {
		return
	}
	d := (*storageDeviceDescriptor)(unsafe.Pointer(&buf[0]))
	switch d.BusType {
	case busTypeNvme:
		s.Kind = DiskKindNVMe
	case busTypeSata, busTypeAta:
		s.Kind = DiskKindSATA
	}
	s.Model = descriptorString(buf, int(d.ProductIdOffset))
}

// descriptorString reads a NUL-terminated identity string (product,
// vendor, revision or serial) out of a STORAGE_DEVICE_DESCRIPTOR's
// string region. The struct documents these as UTF-16, but the storage
// stack has also been observed to return plain ASCII, so both are
// handled: a region whose second byte is NUL is UTF-16LE, anything
// else is ASCII. An offset of 0 (or out of range) means "not present"
// and yields "".
func descriptorString(buf []byte, off int) string {
	if off <= 0 || off >= len(buf) {
		return ""
	}
	rest := buf[off:]
	if len(rest) >= 2 && rest[1] == 0 && rest[0] != 0 {
		var out []uint16
		for i := 0; i+1 < len(rest); i += 2 {
			u := binary.LittleEndian.Uint16(rest[i : i+2])
			if u == 0 {
				break
			}
			out = append(out, u)
		}
		if len(out) > 0 {
			return strings.TrimRight(string(utf16.Decode(out)), " \x00")
		}
	}
	end := bytes.IndexByte(rest, 0)
	if end < 0 {
		end = len(rest)
	}
	return strings.TrimRight(string(rest[:end]), " \x00")
}

// queryTemp fills the temperature from the device temperature property.
// The first reported sensor is used; a drive whose stack exposes no
// sensor (InfoCount 0) keeps the field omitted.
func (n *windowsDisks) queryTemp(h syscall.Handle, s *DiskSample) {
	buf, err := n.storageQuery(h, propertyIdDeviceTemperature, 512)
	if err != nil || len(buf) < temperatureInfoOffset+2 {
		return
	}
	d := (*storageTemperatureDescriptor)(unsafe.Pointer(&buf[0]))
	if d.InfoCount == 0 {
		return
	}
	u := uint16(buf[temperatureInfoOffset]) | uint16(buf[temperatureInfoOffset+1])<<8
	s.TempC = f64ptr(float64(int16(u)))
}

// queryThroughput fills the read/write rates from the cumulative disk
// performance counters (delta against the previous sample). The first
// sample only stores the baseline.
func (n *windowsDisks) queryThroughput(name string, h syscall.Handle, s *DiskSample) {
	var perf diskPerformance
	var returned uint32
	err := syscall.DeviceIoControl(h, ioctlDiskPerformance, nil, 0,
		(*byte)(unsafe.Pointer(&perf)), uint32(unsafe.Sizeof(perf)), &returned, nil)
	if err != nil {
		return
	}
	prev, has := n.prev[name]
	n.prev[name] = [2]int64{perf.BytesRead, perf.BytesWritten}
	if !has {
		return // first sample only stores the baseline
	}
	s.ReadBps = f64ptr(float64(perf.BytesRead - prev[0]))
	s.WriteBps = f64ptr(float64(perf.BytesWritten - prev[1]))
}

// warnDriveOnce reports a per-drive open failure once: a drive that
// cannot be opened at all would otherwise repeat it every sample.
func (n *windowsDisks) warnDriveOnce(name string, err error) {
	if n.warned {
		return
	}
	n.warned = true
	n.log.Info("monitor: disk unavailable", "drive", name, "err", err)
}

// physicalDrives lists the physical drives from the DOS device
// namespace. QueryDosDeviceW with a null name returns every device
// name in one NUL-separated buffer, ending with a double NUL.
func (n *windowsDisks) physicalDrives() []string {
	buf := make([]uint16, 64*1024)
	r, _, _ := procQueryDosDev.Call(0, uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	if r == 0 {
		return nil
	}
	cnt := int(r)
	var names []string
	start := 0
	for i := 0; i < int(cnt); i++ {
		if buf[i] == 0 {
			name := syscall.UTF16ToString(buf[start:i])
			if strings.HasPrefix(name, "PhysicalDrive") {
				names = append(names, name)
			}
			start = i + 1
		}
	}
	sort.Strings(names)
	return names
}
