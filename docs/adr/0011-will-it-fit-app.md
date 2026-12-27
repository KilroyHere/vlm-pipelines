# ADR-0011: "Will it fit?" app: photos for looks, tape measure for fit

- Status: accepted (owner: "Build first version", 2026-12-27)
- Date: 2026-12-27

## Context
The app has to be useful on any phone, without LiDAR and without a GPU behind it. We
tested building the room from ordinary photos with MapAnything (Apache weights, CPU) on
three ARKitScenes rooms against their LiDAR scans, setting the scale from one wall:

| Room | 8 photos | 20 photos |
|---|---|---|
| 42445441 | other wall 3 % off | 1.5 % |
| 47204607 | not measured (the check compared a partial wall) | 5-6 % |
| 48018379 | failed: half the room not photographed | far wall missing, 7 of 20 photos placed right |

Frames were picked from a video sweep using the scan, so this isn't yet evidence about
photos people take themselves.

## Decision
1. **Measurements decide the fit.** Main wall, room depth and narrowest door are typed.
   Nothing derived from a photo feeds the fit check. A size read from a listing screenshot
   is only filled in when it is printed there, and the user confirms it.
2. **One self-contained page** (`roomlayout/app/static/index.html`): fit check, 3D room,
   procedural furniture. It runs hosted as a Claude artifact or from
   `python -m roomlayout.app`, and works with every AI feature absent.
3. **Claude is optional and never trusted with geometry.** It reads the listing, matches
   colours, doors and windows from photos, and proposes arrangements; the page checks each
   proposal and rejects any that fail.
4. **The photo room is an out-of-process worker** (ADR-0004, `workers/mapanything`). Its
   surfaces are stretched to the measured walls (`app/photoroom.py`), rated good, rough or
   partial, and refused when it disagrees with the tape by more than 30 %.

## Consequences
- A bad photo set costs realism, never a wrong answer.
- The page's fit rules are its own small JavaScript version (one rectangle, one door), not
  `roomlayout.fit`. Real room outlines, several new pieces at once and L-shaped footprints
  still need the Python solver.
- The hosted page has no photo room: that needs a server we would have to run and pay for.
