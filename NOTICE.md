# Attributions and third-party licenses

`epanet-mcp` is distributed under **GPL-3.0** (see `LICENSE`). Author: Iker Zorrilla Vázquez.

## Origin
- Derived from [*mcp-server-epanet*](https://github.com/KWR-Water/epanet-mcp-server) by KWR (Dennis Zanutto and Christos Michalopoulos, GPL-3.0). The changes are listed in `README.md`.

## Dependencies (installed with `uv`, not included in this repository)
| Package | Use | License |
|---|---|---|
| epyt | EPANET toolkit interface | EUPL-1.2 |
| mcp (Python SDK) | MCP server | MIT |
| pydantic | data validation | MIT |
| click, httpx, numpy | utilities and computation | BSD-3-Clause (numpy also includes 0BSD, MIT, Zlib and CC0 parts) |

All of them are compatible with distribution under GPL-3.0 (the EUPL-1.2 lists it as a compatible licence).

## Example networks
The files in `examples/` are the copies distributed with KWR's server, unchanged. They are published benchmarks:
- **Hanoi**: Fujiwara, O. and Khang, D. B. (1990), *A two-phase decomposition method for optimal design of looped water distribution networks*, Water Resources Research 26(4), 539-549, https://doi.org/10.1029/WR026i004p00539. The file header credits the version by Bragalli, D'Ambrosio, Lee, Lodi and Toth (2008).
- **Anytown**: Walski, T. M. et al. (1987), *Battle of the Network Models: Epilogue*, Journal of Water Resources Planning and Management 113(2), 191-203, https://doi.org/10.1061/(ASCE)0733-9496(1987)113:2(191).
- **Balerma**: Reca, J. and Martínez, J. (2006), *Genetic algorithms for the design of looped irrigation water distribution networks*, Water Resources Research 42(5), https://doi.org/10.1029/2005WR004383.
