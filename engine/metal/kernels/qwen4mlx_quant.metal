inline uint q4mlx_unpack(const device uint* packed, uint index, uint bits) {
    if (bits == 4) return (packed[index >> 3] >> ((index & 7) * 4)) & 15u;
    if (bits == 8) return (packed[index >> 2] >> ((index & 3) * 8)) & 255u;
    const uint bit = index * 5;
    const uint word = bit >> 5;
    const uint shift = bit & 31;
    if (shift <= 27) return (packed[word] >> shift) & 31u;
    const ulong pair = ulong(packed[word]) | (ulong(packed[word + 1]) << 32);
    return uint((pair >> shift) & 31ul);
}

inline float q4mlx_to_float(const device uchar* values, uint index, uint type) {
    if (type == 0) return reinterpret_cast<const device float*>(values)[index];
    const ushort raw = reinterpret_cast<const device ushort*>(values)[index];
    if (type == 2) return as_type<float>(uint(raw) << 16);
    return float(as_type<half>(raw));
}

inline float q4mlx_round_scale(float value, uint type) {
    if (type == 2) {
        uint bits = as_type<uint>(value);
        if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu))
            return as_type<float>(((bits >> 16) | 0x40u) << 16);
        bits += 0x7fffu + ((bits >> 16) & 1u);
        return as_type<float>(bits & 0xffff0000u);
    }
    if (type == 1) return float(half(value));
    return value;
}
