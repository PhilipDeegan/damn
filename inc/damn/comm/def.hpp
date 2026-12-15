#ifndef DAMN_COMM_DEF_HPP
#define DAMN_COMM_DEF_HPP

// damn::comm's vocabulary, every backend's: doc/comm/comm.md

#include <cstddef>
#include <cstdint>

namespace damn::comm
{
enum class Op : std::uint8_t { sum, min, max };

// what a process may do with its threads (MPI's thread levels)
enum class Threads : std::uint8_t { single, funneled, serialized, multiple };

// a message of a size not known to the receiver: its sender and size
struct Message
{
    int source        = 0;
    std::size_t bytes = 0;
};

} // namespace damn::comm

#endif // DAMN_COMM_DEF_HPP
