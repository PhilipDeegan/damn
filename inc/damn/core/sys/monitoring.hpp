#ifndef DAMN_CORE_SYS_MONITORING_HPP
#define DAMN_CORE_SYS_MONITORING_HPP

#include "damn/core/logger.hpp"

#include <atomic>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>


namespace damn::core
{

// counts per operation name, process wide: its static functions thread safe (one lock; the
//  particle arrays' constructions and reserves log from the pools' threads), an instance's own
//  (print, a MOVE()d one's ops) not
struct MemoryMonitoring
{
    static auto& INSTANCE()
    {
        static MemoryMonitoring i;
        return i;
    }

    void static LOG(std::string s)
    {
        for (std::string const needle : {"damn::core::", "damn::"})
            for (auto pos = s.find(needle); pos != std::string::npos; pos = s.find(needle))
                s.erase(pos, needle.size());
        std::scoped_lock lock{mutex_()};
        INSTANCE().ops[s] += 1;
    }

    std::size_t static COUNT(std::string const& s)
    {
        std::scoped_lock lock{mutex_()};
        auto const& ops = INSTANCE().ops;
        auto const it   = ops.find(s);
        return it == ops.end() ? 0 : it->second;
    }

    void static RESET()
    {
        std::scoped_lock lock{mutex_()};
        INSTANCE().ops.clear();
    }

    auto static MOVE()
    {
        std::scoped_lock lock{mutex_()};
        MemoryMonitoring mm{std::move(INSTANCE().ops)};
        INSTANCE().ops = {};
        return mm;
    }

    void print() const
    {
        for ([[maybe_unused]] auto const& [k, v] : ops)
        {
            DAMN_LOG_LINE_SS(k << " " << v);
        }
    }

    void static PRINT()
    {
        std::scoped_lock lock{mutex_()};
        INSTANCE().print();
    }

    std::unordered_map<std::string, std::size_t> ops;

    static std::mutex& mutex_()
    {
        static std::mutex m;
        return m;
    }
};



struct MemoryMonitor
{
    void create() { MemoryMonitoring::LOG(s + "::construct"); }
    void copy() { MemoryMonitoring::LOG(s + "::copy_construct"); }
    void move() { MemoryMonitoring::LOG(s + "::move_construct"); }
    void move_assign() { MemoryMonitoring::LOG(s + "::move_assign"); }
    void copy_assign() { MemoryMonitoring::LOG(s + "::copy_assign"); }

    std::string s;
};



// bytes allocated and not yet freed, one count per Tag (MonitoredAllocator's Live): thread safe
template<typename Tag>
struct LiveBytes
{
    static std::atomic<std::size_t>& live()
    {
        static std::atomic<std::size_t> bytes{0};
        return bytes;
    }
    static std::size_t get() { return live().load(std::memory_order_relaxed); }
};

// Super_t (an allocator of T) monitored. Live a LiveBytes: the bytes it holds counted there (thread
//  safe, memory reports). Live void: every allocation logged as "MonitoredAllocator::allocate",
//  tests counting a container's allocations (MemoryMonitoring::COUNT, not thread safe) whatever
//  allocator it uses, without replacing the global operator new
template<typename T, typename Super_t = std::allocator<T>, typename Live = void>
struct MonitoredAllocator : Super_t
{
    using value_type = T;

    template<typename U>
    struct rebind
    {
        using other = MonitoredAllocator<
            U, typename std::allocator_traits<Super_t>::template rebind_alloc<U>, Live>;
    };

    MonitoredAllocator() = default;
    explicit MonitoredAllocator(Super_t const& super) noexcept
        : Super_t{super}
    {
    }
    template<typename U, typename USuper_t>
    MonitoredAllocator(MonitoredAllocator<U, USuper_t, Live> const& that) noexcept
        : Super_t{static_cast<USuper_t const&>(that)}
    {
    }

    T* allocate(std::size_t const n)
    {
        auto* const p = std::allocator_traits<Super_t>::allocate(*this, n);
        if constexpr (std::is_void_v<Live>)
            MemoryMonitoring::LOG("MonitoredAllocator::allocate");
        else
            Live::live().fetch_add(n * sizeof(T), std::memory_order_relaxed);
        return p;
    }
    void deallocate(T* const p, std::size_t const n) noexcept
    {
        if constexpr (!std::is_void_v<Live>)
            Live::live().fetch_sub(n * sizeof(T), std::memory_order_relaxed);
        std::allocator_traits<Super_t>::deallocate(*this, p, n);
    }

    template<typename U, typename USuper_t>
    bool operator==(MonitoredAllocator<U, USuper_t, Live> const& that) const noexcept
    {
        return static_cast<Super_t const&>(*this) == static_cast<USuper_t const&>(that);
    }
};

} // namespace damn::core




#endif /* DAMN_CORE_SYS_MONITORING_HPP */
