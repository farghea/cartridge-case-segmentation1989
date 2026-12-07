# SAM 2 baseline (Segmind hosted API, point prompts from ground truth)

## Model
- Segmind `sam-v2-image` (Meta SAM 2; Segmind does not say which size), `POST https://api.segmind.com/v1/sam-v2-image`,
  https://www.segmind.com/models/sam-v2-image/api
- Request: `image` = base64 PNG (512x512, grayscale copied to 3 channels), `prompt` = "" (empty),
  `coordinates` = positive points (`[x,y]` or `[[x,y],...]`), `overlay_mask` = false, `base64` = false.
- Response: 512x512 JPEG with a white mask on black (equal RGB channels), thresholded at 127.
  The cost is in the `X-Cost` response header and the balance is in `X-remaining-credits`.
- Checked with one test call before any other spending: with an empty `prompt` the points are used,
  because the returned mask sits on the given point.
- Segmind's SAM 2 has no box prompt. Box prompts are offered only by `sam3-image` (SAM 3), which was not used.
  `sam-v21-hiera-large` only segments everything automatically and takes no prompt.

## Prompt strategy used ("single" for both classes, one API call per class)
- Firing pin: the most interior pixel of the ground-truth firing pin (distance-transform maximum),
  plus 4 points on a circle at 0.6 x the inscribed radius around it, all sent in one call.
- Breech face: 8 points in the middle of the ring at evenly spaced angles around the primer centre,
  all sent in one call. No negative points.
- Final label map: breech face = its mask minus the firing-pin mask. The firing pin wins where the two masks overlap.

Why this strategy: it is the simple, standard set-up requested (2 calls per image). A strategy
comparison on CV images (`src/sam2_tune.py`) was started and then stopped early when the task was
simplified, so only 3 CV images were scored (`tuning.csv`):
firing-pin Dice 0.842 (single call) vs 0.850 (one call per point, union) vs 0.193 (centre point only);
breech-face Dice after subtracting the firing pin 0.877 (single) vs 0.898 (one call per point with the firing-pin
points as negatives). The differences are small and come from 3 images, so the simpler single-call set-up was kept.
No test image was used for these choices.

## Test results (69 images, `metrics.json`, from `src/evaluate.py`)
| class | Dice micro | IoU micro | Dice mean +- std | IoU mean +- std |
|---|---|---|---|---|
| breech face | 0.8682 | 0.7672 | 0.8761 +- 0.0741 | 0.7866 +- 0.1078 |
| firing pin  | 0.8494 | 0.7382 | 0.8441 +- 0.0966 | 0.7423 +- 0.1439 |

## Calls and cost
- 1 format-check call + 94 tuning calls (3 CV images) + 138 test calls = 233 calls.
- Actual cost from `X-Cost`: about $0.0006–0.0012 per call. Test run $0.142, tuning $0.085, check $0.001,
  so about **$0.23 in total**. The balance went from about $9.75 to $9.52.
- Every call is logged in `calls.csv`, except the first format-check call. Responses are cached in `cache/`.

## Caveat
The prompt points are computed from the ground-truth masks, so this is a best case (oracle prompts),
not an automatic method. It shows how well SAM 2 can outline the regions when told where they are.
It cannot be compared directly with a fully automatic U-Net.

Reproduce: copy `.env.example` to `.env` and put your Segmind key in it, then
`python src/sam2_segmind.py --split test` and
`python src/evaluate.py --pred runs/sam2_segmind/test/pred --split test --out runs/sam2_segmind/metrics.json`.
