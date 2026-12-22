#!/bin/bash
# Install the CUDA 12.4 pieces a Legion `--features cuda` build needs (nvcc, cudart, CCCL, cuBLAS,
# the libcuda stub) onto an Ubuntu ppc64el host, into $PREFIX. Compile and link only; no driver.
#
# CUDA 12.4 is the last CUDA for ppc64le and NVIDIA has no Ubuntu ppc64el repo. This takes
# NVIDIA's ppc64le binaries as conda-forge repackages them (split packages, cuBLAS without its
# static libraries): 14 files, ~233 MB, pinned by sha256. No conda, no rpm, no dpkg tricks.
#
# Needs: curl, ca-certificates, tar, perl (perl-base, always on Ubuntu), zstd.
#   apt-get install -y --no-install-recommends curl ca-certificates zstd
#
# The layout is a normal CUDA root: $PREFIX/bin/nvcc, $PREFIX/nvvm,
# $PREFIX/targets/ppc64le-linux/{include,lib,lib/stubs}. Use it with
#   CUDA_PATH=$PREFIX PATH=$PREFIX/bin:$PATH LIBRARY_PATH=$PREFIX/targets/ppc64le-linux/lib/stubs
#
# Newer glibc (2.41+, e.g. Ubuntu 26.04's 2.43) declares C23's sinpi/cospi/rsqrt, noexcept in C++,
# and CUDA 12.4's crt/math_functions.h re-declares them without it; nvcc then fails on every .cu
# file that includes <cmath>. The fix CUDA 12.9 shipped (noexcept on those declarations) is applied
# below for each function the host glibc declares, so it is a no-op on older glibc (Ubuntu 24.04's
# 2.39) and idempotent.
#
# Not fixable here, so the build must pass it: Ubuntu 26.04's gcc uses IEEE binary128 long double
# (--with-long-double-format=ieee) and its libstdc++ then names __ibm128, which nvcc 12.4's front
# end does not know. Compile CUDA host code with IBM long double, the AC922/RHEL 8 default (libstdc++
# and glibc ship both ABIs):
#   NVCC_APPEND_FLAGS="-Xcompiler=-mcpu=power9,-mtune=power9,-mabi=ibmlongdouble"
set -euo pipefail
PREFIX=${PREFIX:-/opt/cuda-12.4}
CHANNEL=https://conda.anaconda.org/conda-forge
PKGS=(
cb54f14ee517a0f779d78c9551e463a9ff33b994461a80acd8bc353dfb9caaa0 linux-ppc64le/cuda-nvcc-tools-12.4.131-h46f38da_1.conda
49af56bdf1028d90bdf15c9c6ed1e0aab2dd34cae6f84e350aedbc19bb3c65d1 noarch/cuda-nvcc-dev_linux-ppc64le-12.4.131-ha3edaa6_1.conda
d1d50c50df907294daae30850d99e0405267881b2f3dd3228ce5760d7cdd8750 linux-ppc64le/cuda-nvvm-tools-12.4.131-h46f38da_1.conda
ec90a3bc948ea155743611aea928d452e675b9c2b634f6c0712014e7028ad817 noarch/cuda-nvvm-dev_linux-ppc64le-12.4.131-ha3edaa6_1.conda
66fab6f1ef5bab8ba943e3c24b945f48220c38adce360bf675058705a6f708db linux-ppc64le/cuda-crt-tools-12.4.131-ha3edaa6_1.conda
6298829e5dbf72c6276b600863f489ca61460e4ec7305313fec007f1a5f36ee9 noarch/cuda-crt-dev_linux-ppc64le-12.4.131-ha3edaa6_1.conda
ad4793e1c06f996e496ba509a4d1fc929f23cf72c28ba5844bb3e9fb0af962f4 linux-ppc64le/cuda-cudart-12.4.127-h4d352a9_2.conda
d26963c5000c81b2daaaacb81bf4dbc856a83d982ffc58b90636643a6bcb063f noarch/cuda-cudart_linux-ppc64le-12.4.127-h4d352a9_2.conda
b520cd941773077c8b697b0a64203707df45bf4a73f49a270bd7edd908d60e6c noarch/cuda-cudart-dev_linux-ppc64le-12.4.127-h4d352a9_2.conda
d1219111d0a2d5df9c33f264fc4d2513c749297ab3a2d80888ac2de0b30f0a14 noarch/cuda-cudart-static_linux-ppc64le-12.4.127-h4d352a9_2.conda
2a1f0105e49a07665f10bc0b0d04b16e5ab0bfacee13bb8386526f44548b07b3 noarch/cuda-cccl_linux-ppc64le-12.4.127-ha3edaa6_2.conda
d42012d1ce588e5f913232c2459493ad73df33c97ccaee19839dd20f77d29e19 noarch/cuda-driver-dev_linux-ppc64le-12.4.127-h4d352a9_2.conda
e6d1b4bc2ac23b3e963c7d1106cc649f2d2fefabbc9109827cff458053f6f005 linux-ppc64le/libcublas-12.4.5.8-h4d352a9_2.conda
440a1bbafef0a252e60c8dbc4f7b3761466c273eff5b0c3e76edf574263da969 linux-ppc64le/libcublas-dev-12.4.5.8-h4d352a9_2.conda
)
work=$(mktemp -d); trap 'rm -rf -- "$work"' EXIT
cd "$work"
: > urls; : > sums
for ((i = 0; i < ${#PKGS[@]}; i += 2)); do
    f=${PKGS[i+1]##*/}
    printf 'url = "%s/%s"\noutput = "%s"\n' "$CHANNEL" "${PKGS[i+1]}" "$f" >> urls
    printf '%s  %s\n' "${PKGS[i]}" "$f" >> sums
done
curl -fsSL --retry 3 --parallel -K urls
sha256sum -c --quiet sums
# A .conda file is a zip of stored (uncompressed) members; pkg-*.tar.zst holds the files.
conda_pkg() {
    perl -e '
        open(my $f, "<:raw", $ARGV[0]) or die "$ARGV[0]: $!\n"; binmode STDOUT;
        while (read($f, my $h, 30) == 30) {
            my ($sig, $flags, $meth, $size, $nlen, $xlen) = unpack("V x2 v v x8 V x4 v v", $h);
            last unless $sig == 0x04034b50;
            read($f, my $name, $nlen); seek($f, $xlen, 1);
            die "$ARGV[0]: $name is compressed or streamed\n" if $meth != 0 || ($flags & 8);
            if ($name =~ /^pkg-.*\.tar\.zst$/) {
                while ($size > 0) { my $n = read($f, my $b, $size > 1 << 20 ? 1 << 20 : $size) or die; print $b; $size -= $n }
                exit 0;
            }
            seek($f, $size, 1);
        }
        die "$ARGV[0]: no pkg-*.tar.zst member\n";' "$1"
}
mkdir -p "$PREFIX"
for f in *.conda; do
    conda_pkg "$f" | tar --zstd -xf - -C "$PREFIX" --exclude=info --exclude=lib/pkgconfig \
        --exclude='*/libnvptxcompiler_static.a'
done
# glibc's C23 math vs CUDA 12.4 math_functions.h (see the header comment).
mf=$PREFIX/targets/ppc64le-linux/include/crt/math_functions.h
mathcalls=$(find /usr/include -path '*/bits/mathcalls.h' -print -quit)
for fn in sinpi cospi rsqrt; do
    if [ -n "$mathcalls" ] && grep -qE "__MATHCALL(_VEC)? \($fn," "$mathcalls"; then
        echo "glibc declares $fn: marking CUDA's $fn/${fn}f noexcept"
        sed -i -E "s/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float) +${fn}f?\((double|float) x\));/\1 noexcept (true);/" "$mf"
    fi
done
"$PREFIX/bin/nvcc" --version | tail -1
echo "CUDA_PATH=$PREFIX"
