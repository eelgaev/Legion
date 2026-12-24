# Recorded machines

What `src/hw/machine` reads, as recorded on real machines on 2026-12-23, one text file each. Serial
numbers, UUIDs, addresses and host names are not in them. The tests unpack a file into a folder and
read that instead of `/`:

- `path: text` is a small file (`\n` for a line break)
- `path{0-3}/name: text` stands for four of them
- `path -> target` is a link
- `path <<` starts a longer file that ends at `>>`

`<name>.gpus.json` is what the driver says about the GPUs. `old-pc` is made up: an old PC whose slot
is slower than its card.
