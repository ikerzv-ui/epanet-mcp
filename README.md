# epanet-mcp

MCP server to simulate and analyse [EPANET](https://github.com/OpenWaterAnalytics/EPANET) water
distribution networks from Claude, working on **any `.inp` file**: anywhere on the
computer, in a Cowork folder, or dragged into the conversation. Runs on macOS and Windows.

Derived from [KWR's EPANET MCP server](https://github.com/KWR-Water/epanet-mcp-server) by Dennis
Zanutto and Christos Michalopoulos (GPL-3.0). See [what changed](#what-changed-from-the-original) and
[how to cite it](#credits-and-citation).

## Installation

Requires [uv](https://docs.astral.sh/uv/). Clone the repository and register the server, with the full
path of the folder:

```bash
claude mcp add epanet -- uv run --frozen --quiet --python 3.13 --project /path/to/epanet-mcp k-epanet
```

For Claude Desktop, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "epanet": {
      "command": "uv",
      "args": ["run", "--frozen", "--quiet", "--python", "3.13", "--project", "/path/to/epanet-mcp", "k-epanet"]
    }
  }
}
```

- The first run downloads Python and the dependencies, so it needs an internet connection.
- Windows ARM: if a dependency has no ARM build, set the user environment variable
  `UV_PYTHON=cpython-3.13-windows-x86_64-none` and leave out `--python 3.13`.

## Tools

Input data:

- `read_inp` – text of the `.inp`, whole or by sections / IDs, paged.
- `describe_network` – counts, units, demand model, `[TIMES]`, energy, quality, curves, patterns,
  controls, rules and EPANET's validation.
- `describe_element` – everything the file says about one node, link, curve or pattern.
- `save_inp` – save a full `.inp` text (validated) at the absolute path given.
- `modify_network` – structured edits (see the `action` list in its schema); atomic.
- `edit_inp_section` – replace / append / delete a section as raw text; validated.

Results (one EPANET run per file version, cached):

- `run_epanet_simulation` – summary of the period: pressures, velocities, tanks, pumps,
  deficit, quality, warnings.
- `get_pressures_less_than`, `get_pipes_over`, `get_pipes_under` – filters over the period.
- `get_node_results`, `get_link_results` – any EPANET result variable (pressure, head, demand,
  deficit, emitter flow, leakage, quality, flow, velocity, headloss, status, setting, reaction
  rate, friction factor, pump power and efficiency) as summary, min/max/average/range, value at
  a time or time series, with filters, sorting and paging.
- `get_tank_results`, `get_energy_report`, `get_reaction_report`, `get_status_report`,
  `get_system_balance`, `compare_with_observations` (calibration report).

Resource `files://all_networks`.

### How the `.inp` is found

1. Absolute path or `~/...` (with or without the `.inp` extension).
2. Cowork path `/sessions/<id>/mnt/<folder>/file.inp` → looked up as `<folder>/file.inp` under
   `~/Desktop`, `~/Documents`, `~/Downloads`, `~/Claude` and `~`.
3. A bare name → the bundled `examples/`.
4. Not reachable (an attachment in the conversation): read its text and call `save_inp` with the
   full path of the folder the user chose, then use that path.

There is no default working folder: new and modified files go where the user says (modified
copies default to `Modified_<name>.inp` next to the original; for an example or a read-only
folder `output_path` is required).

## Examples

`examples/` holds three benchmark networks, distributed with the original server: `hanoi`, `anytown`
and `Balerma`. Their sources are listed in [`NOTICE.md`](NOTICE.md).

## Long simulations (timeout)

The server has no time limit of its own: a run lasts as long as EPANET needs. Some models need
minutes. EPANET cuts the hydraulic step down to the next status change, so tanks sitting full or
empty, pipes and check valves switching between open and temporarily closed, or pumps that
cannot deliver head can turn a 15 min step into steps of about 1 s (hundreds of thousands of
steps over a week). `describe_network` and the `.rpt` status report show these changes.

If the client gives up before the run ends, raise its tool timeout:

- **Claude Code**: `MCP_TOOL_TIMEOUT` (ms) in the `env` block of `~/.claude/settings.json`
  (`%USERPROFILE%\.claude\settings.json` on Windows), then restart Claude:

  ```json
  "env": { "MCP_TOOL_TIMEOUT": "600000" }
  ```

- **Claude Desktop**: the limit cannot be set in `claude_desktop_config.json`; run the long models
  from Claude Code.

## What changed from the original

Modified in 2026 by Iker Zorrilla Vázquez. `run_epanet_simulation`, `modify_network`,
`get_pressures_less_than`, `get_pipes_over` and the `files://all_networks` resource come from the
original and were extended; the other tools are new.

| Original | This server |
|---|---|
| Only `Networks/` and `Modified/` next to the server, relative to the working directory | `file_name` can be an absolute path, `~/...`, a Cowork sandbox path, or the name of a bundled example |
| `modify_network` rewrote the whole file through epyt (comments, curve types and demand category names lost; POWER pumps +34 % on every save) | Edits work on the text: only the rows touched change, everything else stays byte for byte |
| 4 actions (status, add_pipe, set_diameter, delete_pipe); add_pipe ignored length and roughness | 62 actions covering every editable item of the EPANET 2.2 manual (appendix C.2), plus `edit_inp_section` for raw text |
| Results only at t = 0 and always with DDA | Results over the whole period set in the file's `[TIMES]`, with its own demand model (DDA or PDA) |
| `modify_network` could save files EPANET rejects | Everything is validated by the EPANET toolkit (error codes, not exceptions) before saving; nothing is saved on error |
| `plot_network`, `plot_pressures`, `plot_velocities` (PNG images) | Removed: the network is viewed in EPANET or QGIS |

## Development

```bash
uv run pytest
```

## Credits and citation

If you use this server in your research, cite the original work by KWR:

```bibtex
@software{zanutto2026epanetmcp_software,
  title   = {The {EPANET} {MCP} server},
  author  = {Zanutto, Dennis and Michalopoulos, Christos},
  year    = {2025},
  doi     = {10.5281/zenodo.17771952},
  version = {Concept (all versions)},
}
```

The authors also ask to cite their conference paper: Zanutto, D., Michalopoulos, C. and Savić, D.
(2026), *Conversational Hydraulic Modelling: An Open-source Model Context Protocol Server for
EPANET*, 16th International Conference on Hydroinformatics (HIC 2026), Zaragoza, Spain.

Simulations run on [EPANET](https://github.com/OpenWaterAnalytics/EPANET) through
[EPyT](https://github.com/OpenWaterAnalytics/EPyT).

## License

[GPL-3.0](LICENSE), like the original. Third-party notices are in [`NOTICE.md`](NOTICE.md).
