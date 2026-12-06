// Added by cfz-e (low-memory branch): see CFZ-E-CHANGES.md
//! Compact storage for Pareto fronts.
//!
//! Pareto fronts produced by the QualityUbSolver and StepLbSolver are stored bit-packed in a
//! chunked arena and referenced with 4-byte handles ([`FrontRef`]).
//!
//! A Pareto front is a list of [`ParetoValue`]s with strictly ascending progress and strictly
//! descending quality. It is encoded as:
//! - the number of values `n` (LEB128, 1-3 bytes),
//! - a bit stream (little-endian bit order) containing
//!   - `bp` (5 bits) and `bq` (5 bits): the bit widths of the progress and quality deltas,
//!   - `sp` (4 bits) and `sq` (4 bits): all progress / quality deltas are multiples of `2^sp` /
//!     `2^sq` (e.g. for quantized fronts, see `relax`),
//!   - the first value (16 bits progress, 16 bits quality),
//!   - `n - 1` fields of `bp + bq` bits: `(dp / 2^sp - 1) | (dq / 2^sq - 1) << bp`, where `dp` is the
//!     progress increase and `dq` the quality decrease relative to the previous value.
//!
//! The arena allocates fixed-size chunks (instead of doubling chunk sizes like a bump allocator)
//! so that the amount of memory allocated but not used stays small.

use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use super::ParetoValue;
use super::relax::MemoryOptions;
use std::sync::atomic::AtomicBool;

const CHUNK_BITS: u32 = 20;
const CHUNK_SIZE: usize = 1 << CHUNK_BITS;
const OFFSET_MASK: u32 = (CHUNK_SIZE as u32) - 1;
const MAX_CHUNKS: usize = 1 << (32 - CHUNK_BITS);

/// Handle to a Pareto front stored in a [`FrontArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrontRef(NonZeroU32);

impl FrontRef {
    /// Index of the arena chunk that holds the front.
    pub fn chunk(self) -> u32 {
        self.0.get() >> CHUNK_BITS
    }

    /// Raw handle value. Bit 31 is never set (the arena is limited to 2 GiB).
    pub fn to_raw(self) -> NonZeroU32 {
        self.0
    }

    /// Only for raw values obtained from `to_raw` or values tagged by the user of the handle
    /// (bit 31 set) that are never passed to the arena.
    pub fn from_raw(raw: NonZeroU32) -> Self {
        Self(raw)
    }
}

pub struct FrontArena {
    chunks: Box<[AtomicPtr<u8>]>,
    num_chunks: AtomicUsize,
    /// Partially filled chunks that are currently not used by any writer: `(chunk_idx, offset)`.
    cursors: Mutex<Vec<(u32, u32)>>,
    /// Chunks whose fronts are no longer referenced; their memory is reused by `new_chunk`.
    free_chunks: Mutex<Vec<u32>>,
    /// Memory options of the solve that uses the arena.
    options: MemoryOptions,
    /// Compression (see `MemoryOptions`) is active.
    compressing: AtomicBool,
}

// SAFETY: chunk memory is only written through `FrontArenaWriter`, which owns a disjoint region
// (the unused tail of a chunk) at any point in time. Written regions are never modified again.
unsafe impl Sync for FrontArena {}
unsafe impl Send for FrontArena {}

impl Default for FrontArena {
    fn default() -> Self {
        Self::new()
    }
}

impl FrontArena {
    pub fn new() -> Self {
        Self::with_options(MemoryOptions::default())
    }

    pub fn with_options(options: MemoryOptions) -> Self {
        Self {
            options,
            compressing: AtomicBool::new(options.compress_threshold == 0),
            chunks: (0..MAX_CHUNKS)
                .map(|_| AtomicPtr::new(std::ptr::null_mut()))
                .collect(),
            num_chunks: AtomicUsize::new(0),
            cursors: Mutex::new(Vec::new()),
            free_chunks: Mutex::new(Vec::new()),
        }
    }

    /// Returns a writer that can be used to store new Pareto fronts.
    pub fn writer(&self) -> FrontArenaWriter<'_> {
        let cursor = self.cursors.lock().unwrap().pop();
        let (chunk, offset) = cursor.unwrap_or((u32::MAX, CHUNK_SIZE as u32));
        FrontArenaWriter {
            arena: self,
            chunk,
            offset,
            shared: true,
        }
    }

    /// Returns a writer that never shares its chunks with other writers, so that the chunks
    /// it fills can later be returned with [`FrontArena::recycle_chunk`].
    pub fn exclusive_writer(&self) -> FrontArenaWriter<'_> {
        FrontArenaWriter {
            arena: self,
            chunk: u32::MAX,
            offset: CHUNK_SIZE as u32,
            shared: false,
        }
    }

    /// Stops reusing the partially filled chunks of dropped writers and returns the chunks that
    /// are currently in use. Fronts stored from now on are in other chunks.
    pub fn seal(&self) -> Vec<u32> {
        self.cursors.lock().unwrap().clear();
        let free = self.free_chunks.lock().unwrap();
        (0..self.num_chunks.load(Ordering::Relaxed) as u32)
            .filter(|chunk| !free.contains(chunk))
            .collect()
    }

    /// Marks a chunk filled by an exclusive writer as unused so its memory can be reused.
    /// The caller must guarantee that no `FrontRef` into this chunk is used afterwards
    /// and that the chunk is not the current chunk of a live writer.
    pub fn recycle_chunk(&self, chunk: u32) {
        self.free_chunks.lock().unwrap().push(chunk);
    }

    pub fn options(&self) -> &MemoryOptions {
        &self.options
    }

    /// Whether compression is active (see `MemoryOptions`).
    #[inline]
    pub fn compressing(&self) -> bool {
        self.compressing.load(Ordering::Relaxed)
    }

    /// Memory in use according to the gauge of the memory options.
    pub fn memory_usage(&self) -> usize {
        match self.options.memory_gauge {
            Some(gauge) => gauge(),
            None => self.capacity_bytes(),
        }
    }

    /// Switches compression on if the memory in use reached the threshold.
    /// Returns `true` if compression is active.
    pub fn check_memory(&self) -> bool {
        self.check_memory_with(0)
    }

    /// Same as `check_memory`, but `expected` more bytes are expected to be needed soon.
    pub fn check_memory_with(&self, expected: usize) -> bool {
        if self.compressing() {
            return true;
        }
        if self.options.compress_threshold != usize::MAX
            && self.memory_usage().saturating_add(expected) >= self.options.compress_threshold
        {
            self.compressing.store(true, Ordering::Relaxed);
            log::debug!(
                "FrontArena: compression switched on at {} MiB",
                self.memory_usage() >> 20
            );
            return true;
        }
        false
    }

    fn new_chunk(&self) -> u32 {
        self.check_memory();
        if let Some(idx) = self.free_chunks.lock().unwrap().pop() {
            return idx;
        }
        let idx = self.num_chunks.fetch_add(1, Ordering::Relaxed);
        assert!(idx < MAX_CHUNKS / 2, "FrontArena capacity exceeded");
        let memory: Box<[u8]> = vec![0u8; CHUNK_SIZE].into_boxed_slice();
        let ptr = Box::into_raw(memory) as *mut u8;
        self.chunks[idx].store(ptr, Ordering::Release);
        idx as u32
    }

    #[inline(always)]
    fn ptr(&self, front: FrontRef) -> *const u8 {
        let raw = front.0.get();
        let chunk = self.chunks[(raw >> CHUNK_BITS) as usize].load(Ordering::Acquire);
        // SAFETY: `raw` was returned by `FrontArenaWriter::alloc`,
        // so the chunk exists and the offset is inside of it.
        unsafe { chunk.add((raw & OFFSET_MASK) as usize) }
    }

    /// Bytes reserved by the arena.
    pub fn capacity_bytes(&self) -> usize {
        self.num_chunks.load(Ordering::Relaxed) * CHUNK_SIZE
    }

    /// Returns a view of the stored front.
    #[inline(always)]
    pub fn get(&self, front: FrontRef) -> PackedFront<'_> {
        PackedFront {
            ptr: self.ptr(front),
            _marker: PhantomData,
        }
    }

    pub fn len(&self, front: FrontRef) -> usize {
        self.get(front).len()
    }

    pub fn first(&self, front: FrontRef) -> ParetoValue {
        self.get(front).first()
    }

    /// Returns the first value whose progress is at least `required_progress`.
    pub fn find_progress(&self, front: FrontRef, required_progress: u16) -> Option<ParetoValue> {
        self.get(front).find_progress(required_progress)
    }

    #[cfg(test)]
    pub fn to_vec(&self, front: FrontRef) -> Vec<ParetoValue> {
        let mut values = Vec::new();
        self.get(front)
            .extend_with_offset(ParetoValue::default(), &mut values);
        values
    }
}

/// View of an encoded Pareto front, either stored in a [`FrontArena`] or in a [`PackedBuffer`].
#[derive(Clone, Copy)]
pub struct PackedFront<'a> {
    ptr: *const u8,
    _marker: PhantomData<&'a [u8]>,
}

// SAFETY: the referenced memory is immutable.
unsafe impl Send for PackedFront<'_> {}
unsafe impl Sync for PackedFront<'_> {}

impl PackedFront<'_> {
    pub fn len(self) -> usize {
        Header::read(self.ptr).len
    }

    pub fn first(self) -> ParetoValue {
        Header::read(self.ptr).first
    }

    /// Returns the first value whose progress is at least `required_progress`.
    pub fn find_progress(self, required_progress: u16) -> Option<ParetoValue> {
        decode(self.ptr, &Header::read(self.ptr), |_, value| {
            if value.progress >= required_progress {
                ControlFlow::Break(value)
            } else {
                ControlFlow::Continue(())
            }
        })
    }

    /// Appends all values of the front to `out`, each saturating-added with `offset`.
    pub fn extend_with_offset(self, offset: ParetoValue, out: &mut Vec<ParetoValue>) {
        let header = Header::read(self.ptr);
        let len = header.len;
        out.reserve(len);
        let begin = out.len();
        // SAFETY: len values were reserved above.
        let dst = unsafe { out.as_mut_ptr().add(begin) };
        decode::<()>(self.ptr, &header, |idx, value| {
            unsafe { dst.add(idx).write(value.saturating_add(offset)) };
            ControlFlow::Continue(())
        });
        // SAFETY: all `len` values were initialized above.
        unsafe { out.set_len(begin + len) };
    }
}

/// Growable byte buffer of encoded Pareto fronts, used for short-lived fronts that are freed together.
#[derive(Default)]
pub struct PackedBuffer {
    bytes: Vec<u8>,
}

impl PackedBuffer {
    /// Appends the front (which must not be empty) and returns its offset.
    pub fn push(&mut self, values: &[ParetoValue]) -> u32 {
        let encoding = Encoding::new(values);
        let offset = self.bytes.len();
        self.bytes.resize(offset + encoding.total_bytes, 0);
        encoding.write(values, &mut self.bytes[offset..]);
        u32::try_from(offset).expect("PackedBuffer too large")
    }

    /// Appends all fronts of `other`, returns the offset that must be added to `other`'s offsets.
    pub fn append(&mut self, other: PackedBuffer) -> u32 {
        if self.bytes.is_empty() {
            self.bytes = other.bytes;
            return 0;
        }
        let offset = self.bytes.len();
        self.bytes.extend_from_slice(&other.bytes);
        u32::try_from(offset).expect("PackedBuffer too large")
    }

    pub fn get(&self, offset: u32) -> PackedFront<'_> {
        assert!((offset as usize) < self.bytes.len());
        PackedFront {
            // SAFETY: checked above; `offset` was returned by `push`.
            ptr: unsafe { self.bytes.as_ptr().add(offset as usize) },
            _marker: PhantomData,
        }
    }
}

struct Encoding {
    bp: u32,
    bq: u32,
    sp: u32,
    sq: u32,
    total_bytes: usize,
}

impl Encoding {
    fn new(values: &[ParetoValue]) -> Self {
        let len = values.len();
        assert!(len != 0 && len <= u16::MAX as usize);
        // Largest powers of two that divide all progress / quality deltas.
        let mut all_dp = 0u32;
        let mut all_dq = 0u32;
        for w in values.windows(2) {
            debug_assert!(w[0].progress < w[1].progress && w[0].quality > w[1].quality);
            all_dp |= u32::from(w[1].progress - w[0].progress);
            all_dq |= u32::from(w[0].quality - w[1].quality);
        }
        let sp = std::cmp::min(all_dp.trailing_zeros(), 15);
        let sq = std::cmp::min(all_dq.trailing_zeros(), 15);
        let mut max_dp = 0u32;
        let mut max_dq = 0u32;
        for w in values.windows(2) {
            max_dp |= (u32::from(w[1].progress - w[0].progress) >> sp) - 1;
            max_dq |= (u32::from(w[0].quality - w[1].quality) >> sq) - 1;
        }
        let bp = u32::BITS - max_dp.leading_zeros();
        let bq = u32::BITS - max_dq.leading_zeros();
        let data_bits = HEADER_BITS + (len - 1) * (bp + bq) as usize;
        Self {
            bp,
            bq,
            sp,
            sq,
            total_bytes: leb128_len(len) + data_bits.div_ceil(8),
        }
    }

    fn write(&self, values: &[ParetoValue], out: &mut [u8]) {
        let first = values[0];
        let (bp, bq, sp, sq) = (self.bp, self.bq, self.sp, self.sq);
        let mut pos = write_leb128(out, values.len());
        let mut writer = BitWriter::new(&mut out[pos..]);
        writer.write(u64::from(bp), 5);
        writer.write(u64::from(bq), 5);
        writer.write(u64::from(sp), 4);
        writer.write(u64::from(sq), 4);
        writer.write(u64::from(first.progress), 16);
        writer.write(u64::from(first.quality), 16);
        for w in values.windows(2) {
            let dp = u64::from(w[1].progress - w[0].progress) >> sp;
            let dq = u64::from(w[0].quality - w[1].quality) >> sq;
            writer.write((dp - 1) | ((dq - 1) << bp), bp + bq);
        }
        pos += writer.finish();
        debug_assert_eq!(pos, self.total_bytes);
    }
}

/// Calls `f` for each value of the front (in order) until `f` returns `Break`.
#[inline(always)]
fn decode<B>(
    ptr: *const u8,
    header: &Header,
    mut f: impl FnMut(usize, ParetoValue) -> ControlFlow<B>,
) -> Option<B> {
    let mut value = header.first;
    if let ControlFlow::Break(b) = f(0, value) {
        return Some(b);
    }
    // SAFETY: the data of the front is `header.data_bytes` bytes long.
    let data = unsafe { ptr.add(header.data_offset) };
    let width = (header.bp + header.bq) as usize;
    let mask_field = (1u64 << width) - 1;
    let mask_p = (1u64 << header.bp) - 1;
    let bp = header.bp;
    let (sp, sq) = (header.sp, header.sq);
    let mut bit_pos = HEADER_BITS;
    let mut idx = 1;
    // Fields that can be read with an 8-byte load that stays inside of the encoded front.
    let fast_end = if 8 * header.data_bytes + 7 >= 64 + HEADER_BITS {
        let max_fast_bit_pos = 8 * (header.data_bytes - 8) + 7;
        let num_fast_fields = (max_fast_bit_pos - HEADER_BITS) / width.max(1) + 1;
        std::cmp::min(header.len, 1 + num_fast_fields)
    } else {
        1
    };
    while idx < fast_end {
        // SAFETY: idx < fast_end guarantees that the 8 bytes are inside of the encoded front.
        let word = unsafe {
            u64::from_le(std::ptr::read_unaligned(data.add(bit_pos >> 3) as *const u64))
        };
        let field = (word >> (bit_pos & 7)) & mask_field;
        bit_pos += width;
        value.progress += ((field & mask_p) as u16 + 1) << sp;
        value.quality -= ((field >> bp) as u16 + 1) << sq;
        if let ControlFlow::Break(b) = f(idx, value) {
            return Some(b);
        }
        idx += 1;
    }
    while idx < header.len {
        let word = read_tail(data, bit_pos >> 3, header.data_bytes);
        let field = (word >> (bit_pos & 7)) & mask_field;
        bit_pos += width;
        value.progress += ((field & mask_p) as u16 + 1) << sp;
        value.quality -= ((field >> bp) as u16 + 1) << sq;
        if let ControlFlow::Break(b) = f(idx, value) {
            return Some(b);
        }
        idx += 1;
    }
    None
}


impl Drop for FrontArena {
    fn drop(&mut self) {
        let num_chunks = *self.num_chunks.get_mut();
        for chunk in &self.chunks[..num_chunks] {
            let ptr = chunk.load(Ordering::Relaxed);
            // SAFETY: created with `Box::into_raw` in `new_chunk` with length `CHUNK_SIZE`.
            unsafe {
                drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                    ptr, CHUNK_SIZE,
                )))
            };
        }
    }
}

pub struct FrontArenaWriter<'a> {
    arena: &'a FrontArena,
    chunk: u32,
    offset: u32,
    shared: bool,
}

impl Drop for FrontArenaWriter<'_> {
    fn drop(&mut self) {
        if self.shared && (self.offset as usize) < CHUNK_SIZE {
            self.arena
                .cursors
                .lock()
                .unwrap()
                .push((self.chunk, self.offset));
        }
    }
}

impl<'a> FrontArenaWriter<'a> {
    /// Index of the chunk the writer currently writes to (`u32::MAX` if none yet).
    pub fn current_chunk(&self) -> u32 {
        self.chunk
    }

    /// Stores the Pareto front. Returns `None` if `values` is empty.
    pub fn alloc(&mut self, values: &[ParetoValue]) -> Option<FrontRef> {
        if values.is_empty() {
            return None;
        }
        let encoding = Encoding::new(values);
        let (front_ref, out) = self.reserve(encoding.total_bytes);
        encoding.write(values, out);
        Some(front_ref)
    }

    fn reserve(&mut self, bytes: usize) -> (FrontRef, &'a mut [u8]) {
        assert!(bytes < CHUNK_SIZE);
        if self.offset as usize + bytes > CHUNK_SIZE {
            // The rest of the current chunk (less than one front) is left unused.
            self.chunk = self.arena.new_chunk();
            // Offset 0 of chunk 0 must not be used because it would produce a zero handle.
            self.offset = 1;
        }
        let raw = (self.chunk << CHUNK_BITS) | self.offset;
        let ptr = self.arena.chunks[self.chunk as usize].load(Ordering::Acquire);
        // SAFETY: the region `[offset, offset + bytes)` of the chunk is owned by this writer.
        let out = unsafe {
            std::slice::from_raw_parts_mut(ptr.add(self.offset as usize), bytes)
        };
        self.offset += bytes as u32;
        (FrontRef(NonZeroU32::new(raw).unwrap()), out)
    }
}

const HEADER_BITS: usize = 5 + 5 + 4 + 4 + 16 + 16;

struct Header {
    len: usize,
    data_offset: usize,
    data_bytes: usize,
    bp: u32,
    bq: u32,
    sp: u32,
    sq: u32,
    first: ParetoValue,
}

impl Header {
    #[inline(always)]
    fn read(ptr: *const u8) -> Self {
        // SAFETY: `ptr` points to an encoded front.
        unsafe {
            let (len, data_offset) = read_leb128(ptr);
            let data = ptr.add(data_offset);
            let mut header = [0u8; 8];
            std::ptr::copy_nonoverlapping(data, header.as_mut_ptr(), HEADER_BITS.div_ceil(8));
            let bits = u64::from_le_bytes(header);
            let bp = (bits & 31) as u32;
            let bq = ((bits >> 5) & 31) as u32;
            let sp = ((bits >> 10) & 15) as u32;
            let sq = ((bits >> 14) & 15) as u32;
            let first = ParetoValue::new((bits >> 18) as u16, (bits >> 34) as u16);
            let data_bytes = (HEADER_BITS + (len - 1) * (bp + bq) as usize).div_ceil(8);
            Self {
                len,
                data_offset,
                data_bytes,
                bp,
                bq,
                sp,
                sq,
                first,
            }
        }
    }
}

#[inline(always)]
fn read_tail(data: *const u8, byte: usize, end_byte: usize) -> u64 {
    let mut buffer = [0u8; 8];
    // SAFETY: the bytes `[byte, end_byte)` are inside of the encoded front.
    unsafe { std::ptr::copy_nonoverlapping(data.add(byte), buffer.as_mut_ptr(), end_byte - byte) };
    u64::from_le_bytes(buffer)
}

fn leb128_len(value: usize) -> usize {
    if value < (1 << 7) {
        1
    } else if value < (1 << 14) {
        2
    } else {
        3
    }
}

fn write_leb128(out: &mut [u8], mut value: usize) -> usize {
    let mut i = 0;
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out[i] = byte;
            return i + 1;
        }
        out[i] = byte | 0x80;
        i += 1;
    }
}

#[inline(always)]
unsafe fn read_leb128(ptr: *const u8) -> (usize, usize) {
    let mut value = 0usize;
    let mut i = 0;
    loop {
        let byte = unsafe { *ptr.add(i) };
        value |= usize::from(byte & 0x7f) << (7 * i);
        i += 1;
        if byte & 0x80 == 0 {
            return (value, i);
        }
    }
}

struct BitWriter<'a> {
    out: &'a mut [u8],
    pos: usize,
    buffer: u64,
    buffered_bits: u32,
}

impl<'a> BitWriter<'a> {
    fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            pos: 0,
            buffer: 0,
            buffered_bits: 0,
        }
    }

    fn write(&mut self, value: u64, bits: u32) {
        debug_assert!(bits <= 32);
        self.buffer |= value << self.buffered_bits;
        self.buffered_bits += bits;
        while self.buffered_bits >= 8 {
            self.out[self.pos] = self.buffer as u8;
            self.pos += 1;
            self.buffer >>= 8;
            self.buffered_bits -= 8;
        }
    }

    fn finish(mut self) -> usize {
        if self.buffered_bits != 0 {
            self.out[self.pos] = self.buffer as u8;
            self.pos += 1;
        }
        self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let arena = FrontArena::new();
        let mut writer = arena.writer();
        let fronts: Vec<Vec<ParetoValue>> = vec![
            vec![ParetoValue::new(0, 0)],
            vec![ParetoValue::new(65535, 65535)],
            vec![ParetoValue::new(0, 65535), ParetoValue::new(65535, 0)],
            (0..300)
                .map(|i| ParetoValue::new(i * 3 + 1, 60000 - i * 7))
                .collect(),
            (0..200).map(|i| ParetoValue::new(i, 1000 - i)).collect(),
            (0..50)
                .map(|i| ParetoValue::new(i * 16 + 5, 4000 - i * 32))
                .collect(),
            vec![ParetoValue::new(3, 65535), ParetoValue::new(32771, 3)],
        ];
        let refs: Vec<_> = fronts
            .iter()
            .map(|front| writer.alloc(front).unwrap())
            .collect();
        for (front, front_ref) in fronts.iter().zip(refs) {
            assert_eq!(arena.len(front_ref), front.len());
            assert_eq!(arena.first(front_ref), front[0]);
            assert_eq!(arena.to_vec(front_ref), *front);
        }
        let mut buffer = PackedBuffer::default();
        let offsets: Vec<_> = fronts.iter().map(|front| buffer.push(front)).collect();
        for (front, offset) in fronts.iter().zip(offsets) {
            let mut values = Vec::new();
            buffer
                .get(offset)
                .extend_with_offset(ParetoValue::default(), &mut values);
            assert_eq!(values, *front);
            assert_eq!(buffer.get(offset).len(), front.len());
        }
    }
}
