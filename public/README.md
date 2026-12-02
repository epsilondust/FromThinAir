# Public writing

Learning in public is part of From Thin Air. Posts about the project live in this folder, next to the code, together with their images and their sources. The [journal](../journal/index.html) is the record of the work, and the posts draw on it.

## Posts

| # | Post | Platform | Status |
| --- | --- | --- | --- |
| 0001 | PLAD, PLLM, and From Thin Air | LinkedIn | Published. The text is in [`0001-plad-pllm/post.md`](0001-plad-pllm/post.md) and the renders are in [`0001-plad-pllm/images/`](0001-plad-pllm/images). A shorter plain-text version for the LinkedIn feed is in [`0001-plad-pllm/linkedin.txt`](0001-plad-pllm/linkedin.txt). It has no `sources.md` yet. |
| 0002 | TripoSR and the input camera | LinkedIn | Published. The feed post is in [`0002-triposr-camera/linkedin.txt`](0002-triposr-camera/linkedin.txt) and its picture is in [`0002-triposr-camera/images/`](0002-triposr-camera/images). It draws on journal entries [0003-1](../journal/0003-1-triposr-round-trip.html) and [0003-3](../journal/0003-3-input-camera.html). It has no `post.md` and no `sources.md`. |
| 0003 | SF3D gives the same lean | LinkedIn | Published. The feed post is in [`0003-sf3d-same-lean/linkedin.txt`](0003-sf3d-same-lean/linkedin.txt) and its picture is in [`0003-sf3d-same-lean/images/`](0003-sf3d-same-lean/images). It draws on journal entries [0003-3](../journal/0003-3-input-camera.html) and [0003-4](../journal/0003-4-sf3d.html). The script that ran SF3D is [`0003-sf3d-same-lean/roundtrip_sf3d.py`](0003-sf3d-same-lean/roundtrip_sf3d.py). It has no `post.md` and no `sources.md`. |
| 0004 | TRELLIS.2 turns boxes into rooms | LinkedIn | Draft, not published. The feed post is in [`0004-trellis2-rooms/linkedin.txt`](0004-trellis2-rooms/linkedin.txt) and its picture is in [`0004-trellis2-rooms/images/`](0004-trellis2-rooms/images). It draws on journal entries [0003-3](../journal/0003-3-input-camera.html) and [0003-4](../journal/0003-4-sf3d.html) for the earlier models. The TRELLIS.2 run has no journal entry yet, and the script that ran it is [`0004-trellis2-rooms/roundtrip_trellis.py`](0004-trellis2-rooms/roundtrip_trellis.py). It has no `post.md` and no `sources.md`. |

## Layout

Each post gets one folder, named with a four-digit number and a short slug, such as `0001-plad-pllm/`.

| Path | What it holds |
| --- | --- |
| `README.md` | This page: the list of posts, each with its platform and status. |
| `<NNNN-slug>/post.md` | The article: the long version, with headings and images. |
| `<NNNN-slug>/linkedin.txt` | The feed post: the short plain-text version, ready to paste into LinkedIn. |
| `<NNNN-slug>/images/` | The rendered images the post uses. |
| `<NNNN-slug>/make_images.py` | The script that makes those images from data in the repo. Running it rebuilds every image. |
| `<NNNN-slug>/sources.md` | The papers and links the post cites. |

## Rules

- Every post points to the journal entries it draws on, and every number in a post comes from a journal entry or a script in the repo.
- An image that shows a result is rendered from real traces. An image that only explains an idea is labeled as an illustration.
- A post about a result waits until the result exists. A post about what was learned can go out at any time.
- Authors are credited by name, and every paper is linked.
- Figures are our own renders. Figures from other papers are not copied here.
