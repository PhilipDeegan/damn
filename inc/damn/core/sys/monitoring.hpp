#ifndef DAMN_CORE_SYS_MONITORING_HPP
#define DAMN_CORE_SYS_MONITORING_HPP

#include "damn/core/logger.hpp"

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <utility>


namespace damn::core
{

// not thread safe!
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
        INSTANCE().ops[s] += 1;
    }

    std::size_t static COUNT(std::string const& s)
    {
        auto const& ops = INSTANCE().ops;
        auto const it   = ops.find(s);
        return it == ops.end() ? 0 : it->second;
    }

    void static RESET() { INSTANCE().ops.clear(); }

    auto static MOVE()
    {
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

    void static PRINT() { INSTANCE().print(); }

    std::unordered_map<std::string, std::size_t> ops;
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



// Super_t (an allocator of T) that logs every allocation as "MonitoredAllocator::allocate": tests
//  count a container's allocations (MemoryMonitoring::COUNT) whatever allocator it uses, without
//  replacing the global operator new
template<typename T, typename Super_t = std::allocator<T>>
struct MonitoredAllocator : Super_t
{
    using value_type = T;

    template<typename U>
    struct rebind
    {
        using other
            = MonitoredAllocator<U,
                                 typename std::allocator_traits<Super_t>::template rebind_alloc<U>>;
    };

    MonitoredAllocator() = default;
    explicit MonitoredAllocator(Super_t const& super) noexcept
        : Super_t{super}
    {
    }
    template<typename U, typename USuper_t>
    MonitoredAllocator(MonitoredAllocator<U, USuper_t> const& that) noexcept
        : Super_t{static_cast<USuper_t const&>(that)}
    {
    }

    T* allocate(std::size_t const n)
    {
        MemoryMonitoring::LOG("MonitoredAllocator::allocate");
        return std::allocator_traits<Super_t>::allocate(*this, n);
    }

    template<typename U, typename USuper_t>
    bool operator==(MonitoredAllocator<U, USuper_t> const& that) const noexcept
    {
        return static_cast<Super_t const&>(*this) == static_cast<USuper_t const&>(that);
    }
};

} // namespace damn::core




#endif /* DAMN_CORE_SYS_MONITORING_HPP */
