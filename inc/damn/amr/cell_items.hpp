#ifndef DAMN_AMR_CELL_ITEMS_HPP
#define DAMN_AMR_CELL_ITEMS_HPP

// moving a CellItemData resource's items between patches, item by item unless the resource
// gives its own hooks (ADL): doc/amr/cell_items.md

#include "damn/core/memory/scratch.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <vector>

namespace damn::core
{
template<typename Type, std::size_t dim>
class Point;
template<typename Type, std::size_t dim>
struct Box;
} // namespace damn::core

namespace damn::amr::cell_items
{
namespace detail
{
    template<typename T>
    void write(std::vector<std::byte>& out, T const& v)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        auto const at = out.size();
        out.resize(at + sizeof(T));
        std::memcpy(out.data() + at, &v, sizeof(T));
    }

    template<typename T>
    T read(std::byte const*& at)
    {
        T v;
        std::memcpy(&v, at, sizeof(T));
        at += sizeof(T);
        return v;
    }

    template<typename R, std::size_t dim>
    concept Packs = requires(R& r, R const& cr, core::Box<int, dim> const& box,
                             core::Point<int, dim> const& shift, std::vector<std::byte>& out,
                             std::byte const*& at) {
        pack_items(cr, box, shift, out);
        unpack_items(r, at, shift);
    };
} // namespace detail

// src's items whose cell + shift is in box, appended to out
template<std::size_t dim, typename R>
void pack(R const& src, core::Box<int, dim> const& box, core::Point<int, dim> const& shift,
          std::vector<std::byte>& out)
{
    if constexpr (detail::Packs<R, dim>)
        pack_items(src, box, shift, out);
    else
    {
        auto const count_at = out.size();
        detail::write(out, std::uint64_t{0});
        std::uint64_t count = 0;
        for_each_item(src, [&](auto const& item) {
            if (isIn(cell(item) + shift, box))
            {
                detail::write(out, item);
                ++count;
            }
        });
        std::memcpy(out.data() + count_at, &count, sizeof(count));
    }
}

// what pack wrote, appended to dst with its cells moved by shift; at moves past it
template<std::size_t dim, typename R>
void unpack(R& dst, std::byte const*& at, core::Point<int, dim> const& shift)
{
    if constexpr (detail::Packs<R, dim>)
        unpack_items(dst, at, shift);
    else
    {
        using Item       = typename R::value_type;
        auto const count = detail::read<std::uint64_t>(at);
        for (std::uint64_t i = 0; i < count; ++i)
            append(dst, detail::read<Item>(at), shift);
    }
}

// what pack wrote, as items (their cells as they were); at moves past it
template<typename R>
std::vector<typename R::value_type> read(R const& like, std::byte const*& at)
{
    using Item = typename R::value_type;
    if constexpr (requires { read_items(like, at); })
        return read_items(like, at);
    else
    {
        auto const count = detail::read<std::uint64_t>(at);
        std::vector<Item> items(count);
        if (count)
            std::memcpy(items.data(), at, count * sizeof(Item));
        at += count * sizeof(Item);
        return items;
    }
}

// src's items whose cell + shift is in box appended to dst (the same rank; src may be dst).
//  src may be another resource type of the same items, e.g. a read only handle of them
template<std::size_t dim, typename R, typename S>
void append_from(R& dst, S const& src, core::Box<int, dim> const& box,
                 core::Point<int, dim> const& shift)
{
    if constexpr (requires { append_items_from(dst, src, box, shift); })
        append_items_from(dst, src, box, shift);
    else if constexpr (detail::Packs<R, dim> and detail::Packs<S, dim>)
    {
        core::ScratchVector<std::byte> bytes; // packed first: appending to src itself is safe
        pack_items(src, box, shift, bytes);
        std::byte const* at = bytes.data();
        unpack_items(dst, at, shift);
    }
    else
    {
        using Item          = typename R::value_type;
        auto const selected = [&](auto const& item) { return isIn(cell(item) + shift, box); };
        if (static_cast<void const*>(&src) != static_cast<void const*>(&dst))
        {
            for_each_item(src, [&](auto const& item) {
                if (selected(item))
                    append(dst, item, shift);
            });
            return;
        }
        // the same array: collect first, appending invalidates it
        core::ScratchVector<Item> items;
        for_each_item(src, [&](auto const& item) {
            if (selected(item))
                items.push_back(item);
        });
        for (auto const& item : items)
            append(dst, item, shift);
    }
}

// src's items whose cell + shift is in box into dst, src read no more after (a regrid's last
//  transfer from it): its storage free to take, adopt_items_from(dst, src, box, shift) where the
//  resource has one (e.g. reusing src's arrays), else append_from
template<std::size_t dim, typename R>
void adopt_from(R& dst, R& src, core::Box<int, dim> const& box, core::Point<int, dim> const& shift)
{
    if constexpr (requires { adopt_items_from(dst, src, box, shift); })
        adopt_items_from(dst, src, box, shift);
    else
        append_from(dst, src, box, shift);
}

// after appending to dst (a copy, a regrid), once
template<typename R>
void appended(R& dst)
{
    if constexpr (requires { items_appended(dst); })
        items_appended(dst);
}

// the destinations one operation (a copy) appended to, once each: together if they take it
//  (items_appended_together, e.g. one batch on the device), else each its appended. D a resource
//  or a handle (std::reference_wrapper for a reference)
template<typename D>
void appended_together(std::span<D> const dsts)
{
    if constexpr (requires { items_appended_together(dsts); })
        items_appended_together(dsts);
    else
        for (auto& d : dsts)
            appended(static_cast<std::unwrap_reference_t<D>&>(d));
}

} // namespace damn::amr::cell_items

#endif // DAMN_AMR_CELL_ITEMS_HPP
