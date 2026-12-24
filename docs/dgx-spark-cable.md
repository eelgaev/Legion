# Two DGX Sparks, one cable

How to connect two DGX Sparks (or other GB10 machines) back to back, so that Legion can use the whole cable.

**The part people miss:** one QSFP cable shows up as **two** network ports, and each one carries half of the
bandwidth. If only the first is set up, everything works, but the second half runs with small packets.

## What you need

- One QSFP cable between the two machines. A second one
  [doesn't make it faster](https://build.nvidia.com/spark/connect-two-sparks/stacked-sparks).
- `sudo` on both.

## 1. Find the two ports

```sh
ip -br link | grep np
```

Two of them should be `UP`:

```
enp1s0f1np1      UP
enP2p1s0f1np1    UP
```

If yours end in `f0np0`, the cable is in the other socket. Use those names below.

## 2. Give both an address and jumbo frames

The two halves need two different networks. Pick any that you don't use elsewhere.

**First Spark:**

```sh
sudo nmcli con add type ethernet ifname enp1s0f1np1 con-name QSFP \
  ipv4.method manual ipv4.addresses 192.168.200.1/24 ipv6.method disabled \
  802-3-ethernet.mtu 9000 connection.autoconnect-priority 10

sudo nmcli con add type ethernet ifname enP2p1s0f1np1 con-name QSFP2 \
  ipv4.method manual ipv4.addresses 192.168.201.1/24 ipv6.method disabled \
  802-3-ethernet.mtu 9000 connection.autoconnect-priority 10

sudo nmcli con up QSFP
sudo nmcli con up QSFP2
```

**Second Spark:** the same, with `192.168.200.2/24` and `192.168.201.2/24`.

The settings survive a reboot.

**Why MTU 9000?** Legion sends over RDMA, which has a packet size of its own on top of the network's. The largest is
4,096 bytes, and it only fits if the network's MTU is bigger. With the usual 1500, RDMA falls back to 1,024.

## 3. Check it

On the first Spark:

```sh
ping -c 3 -M do -s 8900 192.168.200.2
ping -c 3 -M do -s 8900 192.168.201.2
ibv_devinfo | grep -E "hca_id|active_mtu"
```

Both pings have to answer, and the two ports with the cable have to say `4096`:

```
hca_id: rocep1s0f1
    active_mtu: 4096 (5)
hca_id: roceP2p1s0f1
    active_mtu: 4096 (5)
```

`1024` means that step 2 is missing for this half, on one of the two machines.

## 4. Start Legion

`--tp-peers` takes the addresses of the **first** port, first Spark first. `--tp-rails 2` uses both halves for the
large transfers.

```sh
# first Spark
legion serve --model M --device cuda --port 8090 --tp-rails 2 \
  --tp-rank 0 --tp-peers 192.168.200.1:7619,192.168.200.2:7619

# second Spark
legion serve --model M --device cuda --tp-rails 2 \
  --tp-rank 1 --tp-peers 192.168.200.1:7619,192.168.200.2:7619
```

In the log, look for `transports=`: it should say `rdma` with two devices in the brackets.

The full command for each model is in [tensor-parallelism.md](tensor-parallelism.md#several-machines).

## Is this InfiniBand?

No, and you don't need it. The cable runs **Ethernet with RoCE**: the direct memory access that InfiniBand is known for,
over Ethernet. Legion uses it by itself.

The Spark's network card is a ConnectX-7. That family can do InfiniBand, but
[going by NVIDIA's forum](https://forums.developer.nvidia.com/t/connecting-dgx-spark-to-mellanox-infiniband-sb7800/355444)
the one in the Spark can't.

## If something is off

| You see | What it is |
|---|---|
| `no RDMA, the all-reduce takes TCP` in the log | The addresses in `--tp-peers` aren't the cable's. Start both with `--tp-transport rdma`: Legion then stops and says why. |
| Only one device after `rdma` | `--tp-rails 2` is missing on one machine, or the second port is down. |
| The second port keeps losing its address | It still asks for one by DHCP. Step 2 fixes that. |

To undo it, on both machines:

```sh
sudo nmcli con delete QSFP QSFP2
```
