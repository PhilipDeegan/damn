#ifndef DAMN_HDF5_LEVEL_TABLE_HPP
#define DAMN_HDF5_LEVEL_TABLE_HPP

// a level's patches' rows in one dataset, patch k's from offsets[k], as VTKHDF does:
// doc/hdf5/level_table.md
// no staging copy: a StridedSpan's stride, or a BoxRegion's sub box, is the memory side's
// hyperslab. Rows and offsets are 64 bit: a 3d run's particles overflow 32 bits

#include "damn/core/def.hpp"

#include "damn/amr/hierarchy.hpp"

#include "damn/comm/comm.hpp"
#include "damn/comm/gather.hpp"

#include "damn/hdf5/h5_file.hpp"

#include "highfive/H5File.hpp"
#include "mkn/kul/strided_span.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace damn::core
{
template<typename T, std::size_t dim>
struct BoxRegion;
template<typename Type, std::size_t dim>
struct Box;
} // namespace damn::core

namespace damn::hdf5
{
struct LevelTable
{
    std::vector<std::uint64_t> offsets{0}; // patches + 1, in level order

    MKN_KUL_FN_SIG_RET std::size_t patches() const { return offsets.size() - 1; }
    MKN_KUL_FN_SIG_RET std::uint64_t total() const { return offsets.back(); }
    MKN_KUL_FN_SIG_RET std::uint64_t offset(std::size_t const k) const { return offsets[k]; }
    MKN_KUL_FN_SIG_RET std::uint64_t rows(std::size_t const k) const
    {
        return offsets[k + 1] - offsets[k];
    }
};

namespace detail
{
    // a type with an HDF5 native type (native_type)
    template<typename T, typename U = std::remove_cv_t<T>>
    bool constexpr has_native_type
        = std::is_same_v<U, double> or std::is_same_v<U, float> or std::is_same_v<U, int>
          or std::is_same_v<U, std::uint32_t> or std::is_same_v<U, std::int64_t>
          or std::is_same_v<U, std::uint64_t>;

    // any other trivially copyable type is stored raw: its bytes as they are in memory, a row of
    //  sizeof(T) uint8 per value (a 2D dataset: rows, bytes)
    template<typename T>
    bool constexpr is_raw = !has_native_type<T> and std::is_trivially_copyable_v<T>;

    template<typename T>
    MKN_KUL_FN_SIG_RET hid_t native_type()
    {
        using U = std::remove_cv_t<T>;
        if constexpr (std::is_same_v<U, double>)
            return H5T_NATIVE_DOUBLE;
        else if constexpr (std::is_same_v<U, float>)
            return H5T_NATIVE_FLOAT;
        else if constexpr (std::is_same_v<U, int>)
            return H5T_NATIVE_INT;
        else if constexpr (std::is_same_v<U, std::uint32_t>)
            return H5T_NATIVE_UINT32;
        else if constexpr (std::is_same_v<U, std::int64_t>)
            return H5T_NATIVE_INT64;
        else if constexpr (std::is_same_v<U, std::uint64_t>)
            return H5T_NATIVE_UINT64;
        else
            static_assert(sizeof(U) == 0, "damn::hdf5: no native HDF5 type");
    }

    // the memory side of a span: n values a stride apart, in a space as long as they reach
    struct MemorySpace
    {
        hid_t id = -1;

        // n raw values of bytes each, stride bytes apart: bytes of each row of stride uint8
        MemorySpace(std::size_t const n, std::size_t const stride, std::size_t const bytes)
        {
            std::array<hsize_t, 2> const extent{n, stride}, start{0, 0}, count{n, bytes};
            id = H5Screate_simple(2, extent.data(), nullptr);
            H5Sselect_hyperslab(id, H5S_SELECT_SET, start.data(), nullptr, count.data(), nullptr);
        }

        MemorySpace(std::size_t const n, std::size_t const stride)
        {
            hsize_t const extent = (n - 1) * stride + 1;
            id                   = H5Screate_simple(1, &extent, nullptr);
            hsize_t const start = 0, step = stride, count = n;
            H5Sselect_hyperslab(id, H5S_SELECT_SET, &start, &step, &count, nullptr);
        }

        // select, a sub box of a buffer over the points of buffer (C order)
        template<std::size_t dim>
        MemorySpace(core::Box<int, dim> const& buffer, core::Box<int, dim> const& select)
        {
            std::array<hsize_t, dim> extent{}, start{}, count{};
            for (std::size_t i = 0; i < dim; ++i)
            {
                extent[i] = static_cast<hsize_t>(buffer.upper[i] - buffer.lower[i] + 1);
                start[i]  = static_cast<hsize_t>(select.lower[i] - buffer.lower[i]);
                count[i]  = static_cast<hsize_t>(select.upper[i] - select.lower[i] + 1);
            }
            id = H5Screate_simple(dim, extent.data(), nullptr);
            H5Sselect_hyperslab(id, H5S_SELECT_SET, start.data(), nullptr, count.data(), nullptr);
        }
        ~MemorySpace() { H5Sclose(id); }
        MemorySpace(MemorySpace const&)            = delete;
        MemorySpace& operator=(MemorySpace const&) = delete;
    };

    // the file side: count rows from offset
    struct FileSpace
    {
        hid_t id = -1;

        FileSpace(hid_t const dataset, std::uint64_t const offset, std::size_t const count)
            : id{H5Dget_space(dataset)}
        {
            hsize_t const start = offset, n = count;
            H5Sselect_hyperslab(id, H5S_SELECT_SET, &start, nullptr, &n, nullptr);
        }

        // a raw dataset's: count rows of bytes from offset
        FileSpace(hid_t const dataset, std::uint64_t const offset, std::size_t const count,
                  std::size_t const bytes)
            : id{H5Dget_space(dataset)}
        {
            std::array<hsize_t, 2> const start{offset, 0}, n{count, bytes};
            H5Sselect_hyperslab(id, H5S_SELECT_SET, start.data(), nullptr, n.data(), nullptr);
        }
        ~FileSpace() { H5Sclose(id); }
        FileSpace(FileSpace const&)            = delete;
        FileSpace& operator=(FileSpace const&) = delete;
    };

    template<typename T>
    MKN_KUL_FN_SIG_RET MemorySpace memory_space(mkn::kul::StridedSpan<T> const& span)
    {
        return {span.size(), span.stride_values()};
    }
    template<typename T, std::size_t dim>
    MKN_KUL_FN_SIG_RET MemorySpace memory_space(core::BoxRegion<T, dim> const& region)
    {
        return {region.span.box, region.select};
    }
    template<typename T>
    MKN_KUL_FN_SIG_RET T* memory_data(mkn::kul::StridedSpan<T> const& span)
    {
        return span.data();
    }
    template<typename T, std::size_t dim>
    MKN_KUL_FN_SIG_RET T* memory_data(core::BoxRegion<T, dim> const& region)
    {
        return region.span.data();
    }

    // a raw column (rows of bytes each, stride apart) as its bytes: H5Dwrite / H5Dread's
    //  arguments
    template<typename T>
    void raw_io(auto&& io, HighFive::DataSet const& ds, std::uint64_t const offset,
                mkn::kul::StridedSpan<T> const& span, std::size_t const bytes = sizeof(T))
    {
        MemorySpace const memory{span.size(), span.stride, bytes};
        FileSpace const file{ds.getId(), offset, span.size(), bytes};
        if (io(ds.getId(), H5T_NATIVE_UINT8, memory.id, file.id, H5P_DEFAULT, span.data()) < 0)
            throw std::runtime_error("damn::hdf5: raw column I/O failed");
    }

    template<typename Span>
    void write_span(HighFive::DataSet const& ds, std::uint64_t const offset, Span const& span)
    {
        using T = typename Span::value_type;
        if (span.size() == 0)
            return;
        if constexpr (is_raw<T>)
            raw_io(H5Dwrite, ds, offset, span);
        else
        {
            auto const memory = memory_space(span);
            FileSpace const file{ds.getId(), offset, span.size()};
            if (H5Dwrite(ds.getId(), native_type<T>(), memory.id, file.id, H5P_DEFAULT,
                         memory_data(span))
                < 0)
                throw std::runtime_error("damn::hdf5::write_rows: H5Dwrite failed");
        }
    }

    template<typename Span>
    void read_span(HighFive::DataSet const& ds, std::uint64_t const offset, Span const& span)
    {
        using T = typename Span::value_type;
        static_assert(!std::is_const_v<T>);
        if (span.size() == 0)
            return;
        if constexpr (is_raw<T>)
            raw_io(H5Dread, ds, offset, span);
        else
        {
            auto const memory = memory_space(span);
            FileSpace const file{ds.getId(), offset, span.size()};
            if (H5Dread(ds.getId(), native_type<T>(), memory.id, file.id, H5P_DEFAULT,
                        memory_data(span))
                < 0)
                throw std::runtime_error("damn::hdf5::read_rows: H5Dread failed");
        }
    }

    // path's dataset, if there, refused unless of T and dims (writing into one of another shape
    //  or type would replace part of each value)
    template<typename T>
    void rows_fit(h5::HighFiveFile& file, std::string const& path,
                  std::vector<std::size_t> const& dims)
    {
        if (!file.exist(path))
            return;
        auto const ds = file.getDataSet(path);
        if (ds.getDimensions() != dims or ds.getDataType() != HighFive::create_datatype<T>())
            throw std::runtime_error("damn::hdf5: " + path
                                     + ": already there with another shape or type");
    }

    // path's dataset of T and dims, created if new: one there of another shape or type refused
    template<typename T>
    MKN_KUL_FN_SIG_RET HighFive::DataSet rows_data_set(h5::HighFiveFile& file,
                                                       std::string const& path,
                                                       std::vector<std::size_t> const& dims)
    {
        rows_fit<T>(file, path, dims);
        return file.create_data_set<T>(path, dims);
    }

    // per local patch in level order its span (rows a LevelRows), write(ds offset, span)
    void write_patch_rows(std::string const& path, auto const& rows, auto const& spans,
                          auto&& write)
    {
        auto const& [level, rank, table] = rows;
        std::size_t local                = 0;
        for (std::size_t k = 0; k < level.patches.size(); ++k)
        {
            if (level.patches[k].rank != rank)
                continue;
            if (local >= spans.size())
                throw std::runtime_error("damn::hdf5::write_rows: fewer spans than local patches");
            auto const& span = spans[local++];
            if (span.size() != table.rows(k))
                throw std::runtime_error("damn::hdf5::write_rows: " + path + ": a span of "
                                         + std::to_string(span.size()) + " for "
                                         + std::to_string(table.rows(k)) + " rows");
            write(table.offset(k), span);
        }
        if (local != spans.size())
            throw std::runtime_error("damn::hdf5::write_rows: more spans than local patches");
    }

    // a dataset every rank creates, rank 0 fills
    template<typename T>
    void write_on_rank_0(h5::HighFiveFile& file, std::string const& path,
                         std::vector<T> const& values)
    {
        auto const ds = file.create_data_set<T>(path, values.size());
        if (comm::rank() == 0)
            write_span(ds, 0,
                       mkn::kul::StridedSpan<T const>{values.data(), values.size(), sizeof(T)});
    }

    template<typename T>
    MKN_KUL_FN_SIG_RET std::vector<T> read_all(h5::HighFiveFile& file, std::string const& path)
    {
        auto const ds = file.getDataSet(path);
        std::vector<T> values(ds.getElementCount());
        read_span(ds, 0, mkn::kul::StridedSpan<T>{values.data(), values.size(), sizeof(T)});
        return values;
    }
} // namespace detail


// a level, this rank and where every patch's rows are: what writing a level's datasets needs
template<std::size_t dim>
struct LevelRows
{
    amr::Level<dim> const& level;
    int rank = 0;
    LevelTable table;
};

// collective: every patch's offsets from the row counts of this rank's patches, in level order
template<std::size_t dim>
MKN_KUL_FN_SIG_RET LevelRows<dim> level_rows(amr::Level<dim> const& level, int const rank,
                                             std::vector<std::uint64_t> const& local_rows)
{
    auto const all = comm::all_gather(local_rows); // per rank, in its level order
    std::vector<std::size_t> next(all.size(), 0);

    LevelTable table;
    table.offsets.reserve(level.patches.size() + 1);
    for (auto const& patch : level.patches)
    {
        auto const r = static_cast<std::size_t>(patch.rank);
        if (r >= all.size() or next[r] >= all[r].size())
            throw std::runtime_error("damn::hdf5::level_table: fewer rows than patches on rank "
                                     + std::to_string(patch.rank));
        table.offsets.push_back(table.offsets.back() + all[r][next[r]++]);
    }
    if (next[static_cast<std::size_t>(rank)] != local_rows.size())
        throw std::runtime_error("damn::hdf5::level_table: more rows than local patches");
    return {level, rank, std::move(table)};
}

namespace detail
{
    template<std::size_t dim>
    MKN_KUL_FN_SIG_RET std::vector<int> flat_boxes(std::vector<core::Box<int, dim>> const& boxes)
    {
        std::vector<int> flat;
        flat.reserve(2 * dim * boxes.size());
        for (auto const& b : boxes)
        {
            for (std::size_t i = 0; i < dim; ++i)
                flat.push_back(b.lower[i]);
            for (std::size_t i = 0; i < dim; ++i)
                flat.push_back(b.upper[i]);
        }
        return flat;
    }

    template<std::size_t dim>
    MKN_KUL_FN_SIG_RET std::vector<core::Box<int, dim>> boxes_of(std::vector<int> const& flat)
    {
        if (flat.size() % (2 * dim) != 0)
            throw std::runtime_error("damn::hdf5: not a list of boxes");
        std::vector<core::Box<int, dim>> boxes(flat.size() / (2 * dim));
        for (std::size_t k = 0; k < boxes.size(); ++k)
            for (std::size_t i = 0; i < dim; ++i)
            {
                boxes[k].lower[i] = flat[2 * dim * k + i];
                boxes[k].upper[i] = flat[2 * dim * k + dim + i];
            }
        return boxes;
    }
} // namespace detail

// boxes, the same on every rank (collective: every rank creates, rank 0 writes)
template<std::size_t dim>
void write_boxes(h5::HighFiveFile& file, std::string const& path,
                 std::vector<core::Box<int, dim>> const& boxes)
{
    detail::write_on_rank_0(file, path, detail::flat_boxes(boxes));
}

template<std::size_t dim>
MKN_KUL_FN_SIG_RET std::vector<core::Box<int, dim>> read_boxes(h5::HighFiveFile& file,
                                                               std::string const& path)
{
    return detail::boxes_of<dim>(detail::read_all<int>(file, path));
}

// group/boxes (patches x 2 dim: lower then upper), group/ids, group/ranks, group/offsets
template<std::size_t dim>
void write_level(h5::HighFiveFile& file, std::string const& group, LevelRows<dim> const& rows)
{
    auto const& [level, rank, table] = rows;
    if (table.patches() != level.patches.size())
        throw std::runtime_error("damn::hdf5::write_level: a table of another level");
    std::vector<core::Box<int, dim>> boxes;
    std::vector<int> ranks;
    std::vector<std::uint32_t> ids;
    for (auto const& p : level.patches)
    {
        boxes.push_back(p.box);
        ids.push_back(p.id);
        ranks.push_back(p.rank);
    }
    write_boxes(file, group + "/boxes", boxes);
    detail::write_on_rank_0(file, group + "/ids", ids);
    detail::write_on_rank_0(file, group + "/ranks", ranks);
    detail::write_on_rank_0(file, group + "/offsets", table.offsets);
}

template<std::size_t dim>
struct StoredLevel
{
    amr::Level<dim> level; // the writer's patches and owners
    LevelTable table;
};

template<std::size_t dim>
MKN_KUL_FN_SIG_RET StoredLevel<dim> read_level(h5::HighFiveFile& file, std::string const& group,
                                               int const number)
{
    auto const boxes = detail::read_all<int>(file, group + "/boxes");
    auto const ids   = detail::read_all<std::uint32_t>(file, group + "/ids");
    auto const ranks = detail::read_all<int>(file, group + "/ranks");

    StoredLevel<dim> stored;
    stored.table.offsets = detail::read_all<std::uint64_t>(file, group + "/offsets");
    if (boxes.size() != 2 * dim * ids.size() or ranks.size() != ids.size()
        or stored.table.patches() != ids.size())
        throw std::runtime_error("damn::hdf5::read_level: inconsistent level in " + group);

    stored.level.number = number;
    for (std::size_t k = 0; k < ids.size(); ++k)
    {
        amr::Patch<dim> p;
        for (std::size_t i = 0; i < dim; ++i)
        {
            p.box.lower[i] = boxes[2 * dim * k + i];
            p.box.upper[i] = boxes[2 * dim * k + dim + i];
        }
        p.id   = ids[k];
        p.rank = ranks[k];
        stored.level.patches.push_back(p);
    }
    return stored;
}

// collective: path holds rows.table.total() rows; each rank writes its patches' rows from
// spans, one per local patch in level order
template<typename Span, std::size_t dim>
void write_rows(h5::HighFiveFile& file, std::string const& path, LevelRows<dim> const& rows,
                std::vector<Span> const& spans)
{
    using T          = std::remove_cv_t<typename Span::value_type>;
    auto const total = rows.table.total();
    auto const ds    = [&]() {
        if constexpr (detail::is_raw<T>)
            return detail::rows_data_set<std::uint8_t>(file, path, {total, sizeof(T)});
        else
            return detail::rows_data_set<T>(file, path, {total});
    }();
    detail::write_patch_rows(path, rows, spans, [&](std::uint64_t const offset, auto const& span) {
        detail::write_span(ds, offset, span);
    });
}

// write_rows of a raw column of any width: per local patch its rows' first bytes each, a span's
//  stride apart (a rank without the column's type writes none)
template<std::size_t dim>
void write_raw_rows(h5::HighFiveFile& file, std::string const& path, LevelRows<dim> const& rows,
                    std::size_t const bytes,
                    std::vector<mkn::kul::StridedSpan<std::uint8_t const>> const& spans)
{
    auto const ds = detail::rows_data_set<std::uint8_t>(file, path, {rows.table.total(), bytes});
    detail::write_patch_rows(path, rows, spans, [&](std::uint64_t const offset, auto const& span) {
        if (span.size() > 0)
            detail::raw_io(H5Dwrite, ds, offset, span, bytes);
    });
}

// span.size() rows of path from offset, into the span's memory
template<typename Span>
void read_rows(h5::HighFiveFile& file, std::string const& path, std::uint64_t const offset,
               Span const& span)
{
    using T         = typename Span::value_type;
    auto const ds   = file.getDataSet(path);
    auto const rows = [&]() -> std::size_t {
        if constexpr (detail::is_raw<std::remove_cv_t<T>>)
        { // rows of exactly sizeof(T) bytes: another width would read part of each value
            auto const dims = ds.getDimensions();
            if (dims.size() != 2 or dims[1] != sizeof(T))
                throw std::runtime_error("damn::hdf5::read_rows: " + path + ": not rows of "
                                         + std::to_string(sizeof(T)) + " bytes");
            return dims[0];
        }
        else
        { // one value per row: a raw dataset's {rows, bytes} is not one
            if (ds.getDimensions().size() != 1)
                throw std::runtime_error("damn::hdf5::read_rows: " + path
                                         + ": not a one-dimensional column");
            return ds.getElementCount();
        }
    }();
    if (offset + span.size() > rows)
        throw std::runtime_error("damn::hdf5::read_rows: " + path + ": past its end");
    detail::read_span(ds, offset, span);
}

} // namespace damn::hdf5

#endif // DAMN_HDF5_LEVEL_TABLE_HPP
