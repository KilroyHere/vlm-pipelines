# "Will it fit?" app (`roomlayout.app`)

Listing screenshot or typed size -> three tape measurements -> yes / no with margins ->
a 3D room to rearrange. Decisions: ADR-0011.

```bash
python -m roomlayout.app                 # http://localhost:8010/
```

## Two ways to run the page
| | Hosted as a Claude artifact | `python -m roomlayout.app` |
|---|---|---|
| Fit check, 3D room, sharing | yes | yes |
| Read a listing screenshot | yes | no, type the size |
| Match colours, door, windows from photos | yes | set by hand |
| AI arranges the furniture | yes | no |
| 3D room built from photos | no | yes, with a worker |

## Photo room
Set up a worker once ([workers/mapanything](../workers/mapanything/README.md)), then:

```bash
export ROOMLAYOUT_PHOTO_WORKER="/path/to/venv/bin/python workers/mapanything/run.py"
python -m roomlayout.app
```

A worker is any command run as `<command> PHOTO_DIR OUT.npz`; the file format is in
`run.py`. `photoroom.align` finds up, the walls and which wall is which (from the labelled
photos), then stretches the result to the measured width and depth. It returns one mesh per
photo, flattened onto the measured walls and floor; the page drapes the photos over them and
fills unseen parts with the room's own wall and floor colours. **Show my furniture** adds
everything that isn't wall or floor; it is hidden at first and never counts in the fit check. The server listens on
this computer only, refuses other sites, and deletes the photos after each run.

## Limits
- One rectangular room, one door, straight-line door check (no turning on stairs or in
  corridors).
- An L-shaped sofa counts as its full rectangle.
- Furniture is a right-sized simple shape in the product's colour, not the product itself.
- three.js r128 and fonts load from CDNs; without them the page shows a flat plan.
