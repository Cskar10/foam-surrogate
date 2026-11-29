# PALMO's files

Five of the 35 files that NASA's PALMO report carries embedded: Cornelius, *PALMO: An OVERFLOW
Machine Learning Airfoil Performance Database*, NASA/TM-20240014546 (2024),
https://ntrs.nasa.gov/api/citations/20240014546/downloads/1760_Cornelius_TM_120424.pdf, a work of
the US Government (the PDF's SHA-256 is
`e7feb6b938ff1dab561d77c8bec430abcf0cc79d27dafc8d4b3bcc6488b82235`, 2,768,098 bytes). They were
extracted with `pdfdetach -saveall` on 10 November 2026 and are kept here gzipped with
`gzip -9 -n`, otherwise unchanged. `tests/test_palmo_study.py` checks the SHA-256 and the size of
each original after gunzipping, and reads them with `foam_surrogate.palmo`.

| File | What it is | Bytes | SHA-256 of the original |
|---|---|---|---|
| `PALMO_NACA_4_series_cl.txt` | Lift coefficient of the 16 sections at 8 Reynolds numbers, 10 Mach numbers and 41 angles | 2,713,803 | `0eb183fc9d6089882a6d80537da06ec100dc7382a9e8ff6fbe719f4d583d8220` |
| `PALMO_NACA_4_series_cd.txt` | Drag coefficient at the same points | 2,689,493 | `f6aca706604b713c0bc70632063cd239a8ddc536cbd8987171eda0f33335f3fe` |
| `NACA_0012_CFD.txt` | The NACA 0012 as the report's Appendix I gives it for the runs ("the airfoil coordinate files used in AFTGen"): 3,001 points round the section, though the report's text speaks of 10,000 | 112,550 | `00088d806d7415aadd64cd1c565dba881e505a1a7121d6607df0a168c14f371b` |
| `NACA_2412_CFD.txt` | The NACA 2412, the same way | 112,551 | `83851c44e28ab51cf03a6f5a4fc3ffe6334ed98882dce090867307b973625723` |
| `NACA_4412_CFD.txt` | The NACA 4412, the same way | 112,551 | `4de9b67b77cdfd83a9bf8fd96594c110ff271544332ac89cd1f95f39013b31f9` |

The tables' rows follow a header line (`Airfoil, %Camber, %Thickness, Reynolds#, Mach#, Alpha, cl,
ln(Reynolds#)`), with the section's designation written as a number (12 for the NACA 0012) and
CRLF line ends. The coordinate files run from the trailing edge over the upper surface to the
leading edge and back under the lower surface, and end on the upper corner of the trailing edge,
which is open by 0.25% of the chord.
