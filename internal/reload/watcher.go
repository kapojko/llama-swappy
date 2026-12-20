// Package reload watches the application configuration file and invokes
// a callback when its contents may have changed.
package reload

import (
	"context"
	"log/slog"
	"path/filepath"
	"sync"
	"time"

	"github.com/fsnotify/fsnotify"
)

const debounceInterval = 200 * time.Millisecond

// Watcher watches one configuration file. The callback is invoked
// serially from the watcher goroutine after a short debounce period.
type Watcher struct {
	path      string
	log       *slog.Logger
	onChange  func()
	fs        *fsnotify.Watcher
	cancel    context.CancelFunc
	done      chan struct{}
	closeOnce sync.Once
}

// New starts watching path. Watching the parent directory, rather than
// the file itself, keeps the watch alive when an editor replaces the file
// with a rename. A failure to initialize the watcher is returned to the
// caller; the caller may choose to continue without automatic reload.
func New(ctx context.Context, path string, log *slog.Logger, onChange func()) (*Watcher, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	if log == nil {
		log = slog.Default()
	}
	fs, err := fsnotify.NewWatcher()
	if err != nil {
		return nil, err
	}
	if err := fs.Add(filepath.Dir(abs)); err != nil {
		_ = fs.Close()
		return nil, err
	}
	watchCtx, cancel := context.WithCancel(ctx)
	w := &Watcher{
		path:     filepath.Clean(abs),
		log:      log,
		onChange: onChange,
		fs:       fs,
		cancel:   cancel,
		done:     make(chan struct{}),
	}
	go w.run(watchCtx)
	return w, nil
}

// Close stops the watcher and waits for its goroutine to exit. It is
// safe to call Close more than once.
func (w *Watcher) Close() {
	if w == nil {
		return
	}
	w.closeOnce.Do(func() {
		w.cancel()
		_ = w.fs.Close()
		<-w.done
	})
}

func (w *Watcher) run(ctx context.Context) {
	defer close(w.done)
	var timer *time.Timer
	var timerC <-chan time.Time
	defer func() {
		if timer != nil {
			timer.Stop()
		}
	}()

	for {
		select {
		case <-ctx.Done():
			return
		case event, ok := <-w.fs.Events:
			if !ok {
				return
			}
			if !w.matches(event) {
				continue
			}
			if timer == nil {
				timer = time.NewTimer(debounceInterval)
			} else {
				if !timer.Stop() {
					select {
					case <-timer.C:
					default:
					}
				}
				timer.Reset(debounceInterval)
			}
			timerC = timer.C
		case <-timerC:
			timerC = nil
			if w.onChange != nil {
				w.onChange()
			}
		case err, ok := <-w.fs.Errors:
			if !ok {
				return
			}
			w.log.Warn("config watcher error", "file", w.path, "err", err)
		}
	}
}

func (w *Watcher) matches(event fsnotify.Event) bool {
	if event.Op&(fsnotify.Write|fsnotify.Create|fsnotify.Rename|fsnotify.Remove) == 0 {
		return false
	}
	name, err := filepath.Abs(event.Name)
	return err == nil && filepath.Clean(name) == w.path
}
