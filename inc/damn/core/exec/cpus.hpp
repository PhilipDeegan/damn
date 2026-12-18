#ifndef DAMN_CORE_EXEC_CPUS_HPP
#define DAMN_CORE_EXEC_CPUS_HPP

// logical CPUs: this process's, grouped by core (SMT siblings together), a split into compute
//  and sibling threads, and pinning the calling thread (Linux: sched affinity and sysfs; elsewhere
//  no CPUs are known, nothing is pinned)

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <cstddef>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace damn::core::cpus
{
// a thread's logical CPU, -1: not pinned
struct Placement
{
    std::vector<int> compute{};  // per compute thread, pool by pool
    std::vector<int> siblings{}; // per sibling pool thread
    int main = -1;               // the configuring (calling) thread
};

// the logical CPUs this process may run on, ascending (none known: empty)
MKN_KUL_FN_SIG_RET inline std::vector<int> allowed()
{
    std::vector<int> cpus;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
            if (CPU_ISSET(cpu, &set))
                cpus.push_back(cpu);
#endif
    return cpus;
}

// cpu's core, as the lowest logical CPU on it (its own number if sysfs does not say)
MKN_KUL_FN_SIG_RET inline int core_of(int const cpu)
{
    std::ifstream in{"/sys/devices/system/cpu/cpu" + std::to_string(cpu)
                     + "/topology/thread_siblings_list"};
    int first = cpu;
    if (!(in >> first))
        return cpu;
    return first;
}

// the allowed CPUs by core (cores ascending), each core's CPUs ascending
MKN_KUL_FN_SIG_RET inline std::vector<std::vector<int>> cores()
{
    std::map<int, std::vector<int>> by_core;
    for (auto const cpu : allowed())
        by_core[core_of(cpu)].push_back(cpu);
    std::vector<std::vector<int>> out;
    for (auto& [core, cpus] : by_core)
        out.push_back(std::move(cpus));
    return out;
}

// compute threads on the first CPU of as many cores, sibling thread k on compute thread k's
//  core's second CPU, the main thread on the first core's second CPU (no SMT: its first). Throws
//  if there are too few cores, or the compute cores have too few siblings; no CPUs known:
//  nothing pinned
MKN_KUL_FN_SIG_RET inline Placement split(std::size_t const compute, std::size_t const siblings)
{
    auto const by_core = cores();
    if (by_core.empty())
        return {};
    if (compute > by_core.size())
        throw std::runtime_error("damn::core::cpus::split: " + std::to_string(compute)
                                 + " compute threads, " + std::to_string(by_core.size())
                                 + " cores allowed");
    Placement p;
    for (std::size_t c = 0; c < compute; ++c)
        p.compute.push_back(by_core[c][0]);
    for (std::size_t c = 0; c < compute and p.siblings.size() < siblings; ++c)
        if (by_core[c].size() > 1)
            p.siblings.push_back(by_core[c][1]);
        else
            break; // sibling k stays on compute thread k's core
    if (p.siblings.size() < siblings)
        throw std::runtime_error("damn::core::cpus::split: " + std::to_string(siblings)
                                 + " sibling threads, " + std::to_string(p.siblings.size())
                                 + " SMT siblings on the compute cores");
    p.main = by_core[0].size() > 1 ? by_core[0][1] : by_core[0][0];
    return p;
}

// the calling thread on any of cpus (none: left as is); false if it could not be (or no
//  pinning here)
inline bool pin(std::vector<int> const& cpus)
{
    if (cpus.empty())
        return true;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (auto const cpu : cpus)
        CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    return false;
#endif
}

// the calling thread on cpu (-1: left as is)
inline bool pin(int const cpu)
{
    return cpu < 0 or pin(std::vector{cpu});
}

// the logical CPU the calling thread is on now, -1 if not known
MKN_KUL_FN_SIG_RET inline int current()
{
#if defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
}
} // namespace damn::core::cpus

#endif // DAMN_CORE_EXEC_CPUS_HPP
