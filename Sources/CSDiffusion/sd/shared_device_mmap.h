#ifndef __SHARED_DEVICE_MMAP_H__
#define __SHARED_DEVICE_MMAP_H__

// Build 9: shared device-wrap registry for ModelLoader::mmap_tensors.
//
// One checkpoint file backs several resources (conditioner, diffusion,
// VAE), and each resource owns a ModelLoader with its own device-buffer
// cache. A device wrap makes the WHOLE file resident on the device, and
// the model manager's residency ledger counts every wrap at full file
// size, so loaders must share ONE wrap per (file, device) instead of
// each wrapping the file again (Build 8 root cause: tracked weights of
// 2x the 6,617 MiB file exceeded the Metal working-set budget and the
// first UNet segment params buffer was refused).
//
// The registry itself holds only weak_ptrs. A registered wrap stays
// adoptable exactly as long as some holder keeps the wrap object alive;
// in the engine that ownership is provided by aliasing shared_ptrs
// (see ModelLoader::mmap_tensors), NOT by the registry and NOT by any
// single loader's file data, so invalidating a loader's file data
// cannot orphan a wrap that tensor stores still use.
//
// This header is intentionally free of ggml/sd types so the decision
// logic can be unit-tested on the host (tools/hosttest/
// shared_wrap_registry_test.cpp). The Wrap type must expose:
//   size_t size;
//   size_t max_tensor_size;

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

enum class SharedWrapVerdict {
    Adopt,              // a live compatible wrap exists; use it
    NoEntry,            // nothing was ever published for this (file, device)
    Expired,            // an entry exists but its wrap is gone (no holder left)
    SizeMismatch,       // a live wrap exists but views a different-sized mapping
    MaxTensorTooSmall,  // a live wrap exists but was created for a smaller max tensor
};

inline const char* shared_wrap_verdict_name(SharedWrapVerdict verdict) {
    switch (verdict) {
        case SharedWrapVerdict::Adopt: return "adopt";
        case SharedWrapVerdict::NoEntry: return "no-entry";
        case SharedWrapVerdict::Expired: return "expired";
        case SharedWrapVerdict::SizeMismatch: return "size-mismatch";
        case SharedWrapVerdict::MaxTensorTooSmall: return "max-tensor-too-small";
    }
    return "unknown";
}

// The pure adoption decision: may the requester (requested_size,
// requested_max_tensor_size) use the registered wrap described by
// (has_entry, entry_alive, entry_size, entry_max_tensor_size)?
inline SharedWrapVerdict evaluate_shared_wrap(bool has_entry,
                                              bool entry_alive,
                                              size_t entry_size,
                                              size_t entry_max_tensor_size,
                                              size_t requested_size,
                                              size_t requested_max_tensor_size) {
    if (!has_entry) {
        return SharedWrapVerdict::NoEntry;
    }
    if (!entry_alive) {
        return SharedWrapVerdict::Expired;
    }
    if (entry_size != requested_size) {
        return SharedWrapVerdict::SizeMismatch;
    }
    if (entry_max_tensor_size < requested_max_tensor_size) {
        return SharedWrapVerdict::MaxTensorTooSmall;
    }
    return SharedWrapVerdict::Adopt;
}

template <typename Wrap, typename Device>
class SharedDeviceMmapRegistry {
public:
    struct Lookup {
        SharedWrapVerdict verdict = SharedWrapVerdict::NoEntry;
        std::shared_ptr<Wrap> wrap;  // set iff verdict == Adopt
        size_t entry_size            = 0;
        size_t entry_max_tensor_size = 0;
    };

    struct PublishResult {
        std::shared_ptr<Wrap> wrap;  // the wrap the caller must use
        bool published_new    = false;  // wrap is the candidate, now registered
        bool adopted_existing = false;  // wrap is a previously registered live wrap
        // When neither flag is set, a live but incompatible wrap is
        // registered for this key: the candidate is used unregistered and
        // prior_verdict / entry_* say why it could not take the slot.
        SharedWrapVerdict prior_verdict = SharedWrapVerdict::NoEntry;
        size_t entry_size               = 0;
        size_t entry_max_tensor_size    = 0;
    };

    Lookup find(const std::string& path, Device device, size_t size, size_t max_tensor_size) {
        std::lock_guard<std::mutex> lock(mutex_);
        Lookup out;
        auto it = entries_.find(Key{path, device});
        if (it == entries_.end()) {
            out.verdict = SharedWrapVerdict::NoEntry;
            return out;
        }
        auto wrap = it->second.lock();
        if (!wrap) {
            entries_.erase(it);
            out.verdict = SharedWrapVerdict::Expired;
            return out;
        }
        out.entry_size            = wrap->size;
        out.entry_max_tensor_size = wrap->max_tensor_size;
        out.verdict               = evaluate_shared_wrap(true, true, wrap->size, wrap->max_tensor_size, size, max_tensor_size);
        if (out.verdict == SharedWrapVerdict::Adopt) {
            out.wrap = wrap;
        }
        return out;
    }

    // Registers `candidate` for (path, device) unless a live compatible
    // wrap is already registered, in which case that wrap wins and the
    // candidate is discarded by the caller. A live INCOMPATIBLE wrap
    // keeps its slot (its holders must keep finding it); the candidate
    // is then returned unregistered.
    PublishResult publish_or_adopt(const std::string& path, Device device, const std::shared_ptr<Wrap>& candidate) {
        std::lock_guard<std::mutex> lock(mutex_);
        PublishResult out;
        auto it = entries_.find(Key{path, device});
        if (it != entries_.end()) {
            if (auto live = it->second.lock()) {
                out.entry_size            = live->size;
                out.entry_max_tensor_size = live->max_tensor_size;
                out.prior_verdict         = evaluate_shared_wrap(true, true, live->size, live->max_tensor_size,
                                                                 candidate->size, candidate->max_tensor_size);
                if (out.prior_verdict == SharedWrapVerdict::Adopt) {
                    out.wrap             = live;
                    out.adopted_existing = true;
                    return out;
                }
                out.wrap = candidate;
                return out;
            }
            entries_.erase(it);
            out.prior_verdict = SharedWrapVerdict::Expired;
        }
        entries_[Key{path, device}] = candidate;
        out.wrap                    = candidate;
        out.published_new           = true;
        return out;
    }

private:
    using Key = std::pair<std::string, Device>;
    std::mutex mutex_;
    std::map<Key, std::weak_ptr<Wrap>> entries_;
};

#endif  // __SHARED_DEVICE_MMAP_H__
