// Prediction-time rows contain only actual neighbours, sorted by identity. The
// count and fill passes share geometry; checked prefix totals determine storage.
// Tiled rows interleave 32 identities without changing their logical sequence.
// Tile offsets use the grid trailer, or the fallback sort's finished scratch.
#pragma once
#include "row_sort.cuh"
#include "compact_grid.cuh"

// Iteration follows identity order and inserts self at its identity position
// when requested. Physical layout returns slots in that same logical order.
struct Members {
    const std::uint32_t *indices, *order;
    std::uint64_t cursor, stop, self_position;
    unsigned int owner, stride;
    bool include_self, physical, mapped;
    __device__ Members(SolverBuffers b, SolverSettings s, unsigned int i, bool self=false)
        :indices(b.neighbours),order(b.order),cursor(0),self_position(0),owner(i),stride(1),include_self(self),
         physical(s.spatial_order==2),mapped(s.spatial_order!=0) {
        const auto identity=physical ? order[i] : i;
        const auto slot=physical ? i : row_slot(b,s,i);
        stop=b.offsets[identity+1]-b.offsets[identity];
        if (mapped) self_position=order[2*static_cast<std::uint64_t>(s.count)+slot];
        // Do not form a padded lane pointer for an empty row.
        if (stop) {
            if (s.neighbour_layout==1) {
                indices=b.neighbours+tile_offsets(b,s)[slot/32]+slot%32;
                stride=32;
            } else indices=b.neighbours+b.offsets[identity];
        }
    }
    __device__ unsigned int next(unsigned int end) {
        if (include_self && (mapped ? cursor==self_position : (cursor==stop || owner<indices[cursor*stride]))) {
            include_self=false;
            return owner;
        }
        if (cursor==stop) return end;
        const auto member=indices[(cursor++)*stride];
        return mapped && !physical ? order[member] : member;
    }
};

__device__ bool less(Cell a, Cell b) {
    if (a.x!=b.x) return a.x<b.x;
    if (a.y!=b.y) return a.y<b.y;
    if (a.z!=b.z) return a.z<b.z;
    return a.index<b.index;
}
__device__ bool same(Cell a, Cell b) { return a.x==b.x && a.y==b.y && a.z==b.z; }
__device__ Cell cell(Vector p, double width, unsigned int i) {
    return {static_cast<long long>(floor(static_cast<double>(p.x)/width)),
            static_cast<long long>(floor(static_cast<double>(p.y)/width)),
            static_cast<long long>(floor(static_cast<double>(p.z)/width)),i,0};
}

__device__ float fill_separation(Vector owner, Vector candidate, Checked &c) {
    const auto displacement=sub(owner,candidate);
    const auto squared=dot(displacement,displacement);
    const auto distance=__fsqrt_rn(squared);
    // Squaring, adding nonnegative squares and taking the square root cannot
    // turn a nonfinite intermediate into a finite distance. Resolve the
    // original first failing quantity only on that exceptional path.
    if (!isfinite(distance) && !c.error) {
        c.vector(displacement,1);
        c.scalar(squared,2);
        c.scalar(distance,3);
    }
    return distance;
}

// Compact offsets delimit consecutive z cells in a column. Visit their
// concatenated range in the same order while keeping the row bounds checked.
__device__ void fill_compact_row(SolverBuffers b, SolverSettings s, unsigned int i,
                                unsigned int slot, Vector owner_position, Cell origin,
                                std::uint64_t start, std::uint64_t stop, Checked &c) {
    const long long x=origin.x-s.grid_min[0], y=origin.y-s.grid_min[1], z=origin.z-s.grid_min[2];
    const auto x_end=min(static_cast<long long>(s.grid_dims[0]),x+2);
    const auto y_end=min(static_cast<long long>(s.grid_dims[1]),y+2);
    const auto z_begin=max(0LL,z-1);
    const auto z_end=min(static_cast<long long>(s.grid_dims[2]),z+2);
    const auto count=stop-start;
    const unsigned int stride=s.neighbour_layout==1 ? 32 : 1;
    auto *row=b.neighbours;
    // Empty rows need no row pointer, but their candidates must still be checked.
    if (count) row+=stride==32 ? tile_offsets(b,s)[slot/32]+slot%32 : start;
    const auto *offsets=grid_offsets(b,s);
    const auto *indices=grid_indices(b,s);
    std::uint64_t written=0;
    if (z_begin<z_end) {
        for (auto cx=max(0LL,x-1);cx<x_end;++cx) for (auto cy=max(0LL,y-1);cy<y_end;++cy) {
            // Clipped coordinates and the admitted grid size bound both keys.
            const auto column=(static_cast<unsigned int>(cx)*s.grid_dims[1]
                +static_cast<unsigned int>(cy))*s.grid_dims[2];
            const auto end=offsets[column+static_cast<unsigned int>(z_end)];
            for (auto k=offsets[column+static_cast<unsigned int>(z_begin)];k<end;++k) {
                const auto j=indices[k];
                if (i!=j && fill_separation(owner_position,b.position[s.spatial_order==2 ? k : j],c)<s.radius) {
                    if (written==count) { c.error=52; return; }
                    row[written*stride]=j;
                    ++written;
                }
            }
        }
    }
    if (written!=count) c.error=52;
}

__device__ void discover_row(SolverBuffers b, SolverSettings s, unsigned int i,
                             Checked &c, bool fill) {
    const auto position=identity_view(b.position,b,s);
    const auto slot=row_slot(b,s,i);
    if (!fill && s.validate_pairs) for (unsigned int j=0;j<s.count;++j) if (i!=j) {
        separation(position[i],position[j],c);
        if (c.error) break;
    }
    if (c.error) return;
    std::uint64_t cursor=fill ? b.offsets[i] : 0;
    auto start=cursor;
    std::uint64_t stop=fill ? b.offsets[i+1] : 0;
    if (fill && (start>stop || stop>s.entries)) { c.error=52; return; }
    const auto owner_position=s.spatial_order==2 ? b.position[slot] : b.position[i];
    Cell origin=cell(owner_position,s.width,i);
    if (s.grid_cells) {
        if (fill) {
            fill_compact_row(b,s,i,slot,owner_position,origin,start,stop,c);
            return;
        }
        // Adjacent z cells have contiguous scatter ranges. Taking the two
        // column endpoints keeps the checked visits in the same x/y/z order.
        const long long x=origin.x-s.grid_min[0], y=origin.y-s.grid_min[1], z=origin.z-s.grid_min[2];
        const auto x_end=min(static_cast<long long>(s.grid_dims[0]),x+2);
        const auto y_end=min(static_cast<long long>(s.grid_dims[1]),y+2);
        const auto z_begin=max(0LL,z-1);
        const auto z_end=min(static_cast<long long>(s.grid_dims[2]),z+2);
        const auto *offsets=grid_offsets(b,s);
        const auto *indices=grid_indices(b,s);
        if (z_begin<z_end) {
            for (auto cx=max(0LL,x-1);cx<x_end;++cx) for (auto cy=max(0LL,y-1);cy<y_end;++cy) {
                // Compact-grid admission bounds every flattened key to u32.
                const auto column=(static_cast<unsigned int>(cx)*s.grid_dims[1]
                    +static_cast<unsigned int>(cy))*s.grid_dims[2];
                const auto end=offsets[column+static_cast<unsigned int>(z_end)];
                for (auto k=offsets[column+static_cast<unsigned int>(z_begin)];k<end;++k) {
                    const auto j=indices[k];
                    if (i!=j && separation(owner_position,b.position[s.spatial_order==2 ? k : j],c)<s.radius) ++cursor;
                }
            }
        }
        if (!i) b.offsets[0]=0;
        b.offsets[i+1]=cursor;
        return;
    }
    for (int x=-1;x<=1;++x) for (int y=-1;y<=1;++y) {
        // Each z-cell run keeps its own loop. The sorted cursor can advance
        // between all three without repeating the column's lower-bound search.
        Cell target{origin.x+x,origin.y+y,origin.z-1,0,0};
        unsigned int lo=0, hi=s.count;
        while (lo<hi) { auto mid=lo+(hi-lo)/2; if (less(b.cells[mid],target)) lo=mid+1; else hi=mid; }
        auto k=lo;
        for (int z=-1;z<=1;++z) {
            target.z=origin.z+z;
            for (;k<s.count && same(b.cells[k],target);++k) {
                auto j=b.cells[k].index;
                if (i!=j && separation(owner_position,b.position[s.spatial_order==2 ? k : j],c)<s.radius) {
                    if (fill) {
                        if (cursor==stop) { c.error=52; return; }
                        auto target=cursor;
                        if (s.neighbour_layout==1) {
                            const auto offsets=tile_offsets(b,s);
                            target=offsets[slot/32]+(cursor-start)*32+slot%32;
                        }
                        b.neighbours[target]=j;
                    }
                    ++cursor;
                }
            }
        }
    }
    if (fill) {
        if (cursor!=stop) { c.error=52; return; }
    } else {
        if (i==0) b.offsets[0]=0;
        b.offsets[i+1]=cursor;
    }
}
