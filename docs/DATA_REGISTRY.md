# Data registry

Every input image, video or dataset behind a published sample. Raw files live in
`data/raw/<demo>/` (git-ignored) and are re-fetchable with the script named in the row.

| Demo / sample | What | Origin | Author | Licence | Fetch / generate |
|---|---|---|---|---|---|
| count-anything / vegetable-stand | farmers-market produce photo | [Flickr USDAgov 19047618349](https://www.flickr.com/photos/41284017@N08/19047618349) | U.S. Department of Agriculture | Public Domain Mark 1.0 (US federal government work) | `pipelines/count-anything/fetch_samples.py` |
| count-anything / tools | tool flat-lay photo | [Commons: Tools 66.jpg](https://commons.wikimedia.org/wiki/File:Tools_66.jpg) | Wilfredo Rodríguez (Wilfredor) | CC0 1.0 | `pipelines/count-anything/fetch_samples.py` |
| motion-coach / half-squat | CDC "Muscle Strengthening at Home – Half squat", excerpt 16.75–32.65 s | [Commons file](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_Home_-_Half_squat.webm) (SHA-1 `ae93e0db…`) | Centers for Disease Control and Prevention | Public domain (PD-USGov-HHS-CDC, per Commons) | `pipelines/motion-coach/fetch_sample.py` |
| motion-coach / overhead-press | CDC "… – Overhead Press", excerpt 24.2–36.4 s, cropped | [Commons file](https://commons.wikimedia.org/wiki/File:Muscle_Strengthening_at_Home_-_Overhead_Press.webm) (SHA-1 `dc06e551…`) | 〃 | 〃 | 〃 |
| measure-anything / rgbd-cabinet | TUM RGB-D `freiburg3_cabinet`, RGB 1341841297.474593 | [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (Sturm et al., IROS 2012) | TUM Computer Vision Group | CC BY 4.0 | `pipelines/measure-anything/fetch_data.py` |
| measure-anything / rgbd-office | TUM RGB-D `freiburg3_long_office_household`, RGB 1341848028.314908 | 〃 | 〃 | CC BY 4.0 | 〃 |
| measure-anything / planar-desk, planar-floor | rendered scenes with exact ground truth, no third-party textures | self-made (`ma_render.py`, seeds 11 / 23) | project | own work | `pipelines/measure-anything/generate_synthetic.py` |
| paper-to-excel / invoice, order-form, inventory | fictional documents rendered and turned into simulated phone photos | self-made (`make_samples.py`, deterministic) | project | CC0-1.0 | `pipelines/paper-to-excel/make_samples.py` |
| paper-to-excel (rendering only) | Noto Sans JP, Zen Kurenaido fonts — not redistributed | google/fonts @ `66a36c8c` | font authors | SIL OFL 1.1 | fetched by `make_samples.py` |
| change-detection / tools, desk, room, shelf | one real CC0 photo each, **edited by script** into a before/after pair (objects erased/moved/recoloured, two simulated camera views) — partly synthetic | Commons: `Tools 66.jpg` (Wilfredo Rodríguez), `Top Workspace Office.jpg` (Kristin Hardwick), `Markus Spiske 2017-04-25 (Unsplash).jpg` (Markus Spiske), `…Startup Stock (24244438501).jpg` (Pixel.la) | see left | CC0 (Commons API, SHA-1 in `pipelines/change-detection/sources.json`) | `pipelines/change-detection/fetch_samples.py` |
| image-to-3d / armchair, teapot, toy-truck, shoe | museum object photos | Cleveland Museum of Art Open Access: [1990.91](https://clevelandart.org/art/1990.91), [2022.203](https://clevelandart.org/art/2022.203), [1939.696.1](https://clevelandart.org/art/1939.696.1), [1966.482](https://clevelandart.org/art/1966.482) | Cleveland Museum of Art | CC0 1.0 (API `share_license_status: CC0`) | `pipelines/image-to-3d/fetch_samples.py` |
| video-manual / syphon-coffee | coffee brewing how-to, whole clip 67 s | [Commons](https://commons.wikimedia.org/wiki/File:How_to_brew_Coffee_using_the_laws_of_physics_-_with_the_Hario_Syphon_Technica.webm) (SHA-1 `a648ea67…`) | Coffee Circle | CC BY 3.0 (attribution shown in the UI and exports) | `pipelines/video-manual/fetch_samples.py` |
| video-manual / slicing-steak | knife-skills clip, whole 59.5 s | [Commons](https://commons.wikimedia.org/wiki/File:Knife_Skills-_Slicing_Steak_For_Stir_Fry.webm) (SHA-1 `da336dbe…`) | Serious Eats | CC BY 3.0 | 〃 |
| video-manual / chip-polishing | CPU die preparation, excerpt 72 s | [Commons](https://commons.wikimedia.org/wiki/File:How-to_expose_flip_chip_CPU_dies.webm) (SHA-1 `01c8ffbe…`) | Fritzchens Fritz | CC0 1.0 | 〃 |
| product-studio / sneakers, mug, bottle, coffee-pot | product snapshots | StockSnap: [sneakers](https://stocksnap.io/photo/sneakers-shoes-U20YIXFQBC), [mug](https://stocksnap.io/photo/work-desk-9DKMNK4GAG), [bottle](https://stocksnap.io/photo/colored-bottles-GKR7IL8PZO), [coffee-pot](https://stocksnap.io/photo/table-bench-YOIWUBO1MI) | Kristin Hardwick ×2, The World is a Stage, Michal Parzuchowski | CC0 1.0 (stated on each photo page) | `pipelines/product-studio/fetch_samples.py` |
| find-anything / work-desk | study desk photo | [Commons](https://commons.wikimedia.org/wiki/File:B%C3%A0n_h%E1%BB%8Dc_c%E1%BB%A7a_em_Hi%E1%BB%81n_t%E1%BA%A1i_H%C3%B3c_M%C3%B4n_n%C4%83m_2016_(1).jpg) | Phương Huy | Public domain (PD-self) — **replace: a private person's desk, named in the file title** | `pipelines/find-anything/fetch_samples.py` |
| find-anything / tool-wall | garage workbench | [Commons: Garage Workbench - (1).jpg](https://commons.wikimedia.org/wiki/File:Garage_Workbench_-_(1).jpg) | btwashburn (Flickr) | CC BY 2.0 (attribution in the manifest / "Data & models") | 〃 |
| find-anything / kitchen | kitchen during renovation | [Commons](https://commons.wikimedia.org/wiki/File:Kitchen_renovation_project_mostly_finished_tools_still_on_counter.JPG) | Tomwsulcer | CC0 1.0 | 〃 |
| find-anything / office | 1970s office | [Commons / NARA 5999488](https://commons.wikimedia.org/wiki/File:412_DSP_WesternEcology_047_-_DPLA_-_ae0c74a0ffe975fb697cbad119852865.jpg) | Eric Vance, U.S. EPA | Public domain (US federal work) | 〃 |
| empty-room / living-room | furnished living room | [Commons: Living room (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Living_room_(Unsplash).jpg) | Jarosław Ceborski | CC0 1.0 (Unsplash, 2017-05-03) | `pipelines/empty-room/fetch_samples.py` |
| empty-room / office | home office corner | [Commons: My working space (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:My_working_space_(Unsplash).jpg) | Vadim Sherbakov | CC0 1.0 (Unsplash, 2017-06-05) | 〃 |
| empty-room / bedroom | bedroom with a window seat | [Commons: Double bedroom in the Zengin Cafe.jpg](https://commons.wikimedia.org/wiki/File:Double_bedroom_in_the_Zengin_Cafe.jpg) | Moran Tsai | CC0 1.0 (per the Commons record of the Flickr licence) | 〃 |
| pick-and-place / all | Franka Research 3 + Franka Hand description (URDF, meshes) | [frankarobotics/franka_description](https://github.com/frankarobotics/franka_description) @ `7aeeddc4` | Franka Robotics GmbH | Apache-2.0 (LICENSE + NOTICE shipped as `robot-license.txt`) | `pipelines/pick-and-place/fetch_robot.py` |
| pick-and-place / sort-by-color, sort-by-size, mixed-shapes | simulated scenes (primitive objects, table, trays), camera image, depth, recording | generated here | this project | CC0 1.0 | `make infer DEMO=pick-and-place` (twice: simulate, then export) |

Rows for the remaining demos are added when their samples land — see `docs/demos/<id>.md`.

Rules: no employer data, no personal data, no copyrighted characters, nothing whose
licence could not be verified at the source. Prefer the owner's own photos, synthetic
scenes, CC0/public-domain images, and datasets with explicit redistribution terms.
