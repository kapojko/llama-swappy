// Package state holds the immutable configuration and model metadata
// snapshots shared by the model manager and the HTTP proxy.
package state

import (
	"sync"

	"llama-swappy/internal/config"
	"llama-swappy/internal/inspect"
)

// Snapshot is a consistent view of the runtime configuration. Config and
// Infos must be treated as immutable after they are published.
type Snapshot struct {
	Config *config.Config
	Infos  map[string]inspect.Info
}

// Store publishes configuration snapshots to concurrent readers.
type Store struct {
	mu   sync.RWMutex
	snap Snapshot
}

// New creates a store with the initial configuration and metadata.
func New(cfg *config.Config, infos map[string]inspect.Info) *Store {
	if infos == nil {
		infos = map[string]inspect.Info{}
	}
	return &Store{snap: Snapshot{Config: cfg, Infos: infos}}
}

// Get returns the current immutable snapshot.
func (s *Store) Get() Snapshot {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.snap
}

// SetInfos replaces only the metadata map. It is used during initial
// proxy wiring, when the configuration has not yet been reloaded.
func (s *Store) SetInfos(infos map[string]inspect.Info) {
	if infos == nil {
		infos = map[string]inspect.Info{}
	}
	s.mu.Lock()
	s.snap.Infos = infos
	s.mu.Unlock()
}

// ReplaceModels atomically publishes a new configuration and its
// corresponding metadata. The caller must preserve all restart-only
// fields in cfg before calling this method.
func (s *Store) ReplaceModels(cfg *config.Config, infos map[string]inspect.Info) {
	if infos == nil {
		infos = map[string]inspect.Info{}
	}
	s.mu.Lock()
	s.snap = Snapshot{Config: cfg, Infos: infos}
	s.mu.Unlock()
}
