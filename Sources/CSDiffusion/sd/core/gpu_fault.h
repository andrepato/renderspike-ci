#ifndef __SD_CORE_GPU_FAULT_H__
#define __SD_CORE_GPU_FAULT_H__

#include <atomic>

namespace sd {
    // Build 11 (RenderSpike): run-scoped record that a GPU
    // command-buffer failure (e.g. an iOS watchdog kill) occurred
    // and was recovered from during this generate. Set by the
    // execution engine's recovery path (execution_engine.cpp) the
    // moment it resets a latched Metal backend error state;
    // consulted by the preview session (GPU previews stay off for
    // the rest of the run after the first fault). Reset by the
    // wrapper at the start of every generate call. Generation is
    // serialised by the app, so a process-global flag is exact —
    // the same arrangement as the engine's log/preview callbacks.
    namespace gpu_fault {
        inline std::atomic<bool>& flag() {
            static std::atomic<bool> value{false};
            return value;
        }
        inline void note_recovered() {
            flag().store(true);
        }
        inline bool seen() {
            return flag().load();
        }
        inline void reset() {
            flag().store(false);
        }
    }  // namespace gpu_fault
}  // namespace sd

#endif  // __SD_CORE_GPU_FAULT_H__
