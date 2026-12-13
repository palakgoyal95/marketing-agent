# Input and evidence audit

This workspace is `P:\marketing-agent`, whose Git remote is the Marketing Budget Allocation app. A local clone of the official challenge repository failed because shell access to github.com was denied. The supplied files were copied into this workspace's `dataset/` folder; the original `data/` files were left intact.

## Present in the working dataset

All eight requested databases are present in `dataset/`:

| Database | Table rows |
|---|---:|
| `ads.sqlite` | 221 |
| `delivery_report.sqlite` | 2,155 |
| `case_scopes.sqlite` | 1,239 |
| `outcome_reports.sqlite` | 4,571 |
| `secondary_reports.sqlite` | 2,193 |
| `ad_limits.sqlite` | 792 |
| `ab_tests.sqlite` | 210 |
| `video_segment_metrics.sqlite` | 594 |

`marketing_requests.csv` has 500 unique scored case IDs across 30 campaigns. `dataset/output.csv` is a one-line blank template with the required eight-column header. Its hash matches the original `data/output.csv` template.

| Link | Validation result |
|---|---:|
| Scored request rows / unique case IDs | 500 / 500 |
| Scored request cases with case scopes | 500 / 500 |
| Delivery ad IDs missing from ads | 0 |
| Delivery scope IDs missing from case scopes | 0 |
| Outcome report delivery IDs missing | 0 |
| Secondary report delivery IDs missing | 0 |
| Ad-limit scope IDs or ad IDs missing | 0 |
| Ad-limit scope/ad pairs without delivery | 0 |
| A/B test delivery IDs missing | 0 |
| Video metric delivery IDs missing | 0 |

All eight SQLite files have zero declared foreign keys; these cross-database joins were checked directly. Three scope records have no delivery rows; that is not an orphan delivery.

## Required official inputs absent from this workspace

- `AGENTS.md`, official challenge `README.md`, `SUBMISSION.md`, `problem_statement.md`, and `agent_trace_instructions.md` are absent locally. The local `README.md` describes the Marketing Budget Allocation app; the official documents were consulted from the public repository online.
- `dataset/output_json.md` is absent.
- `dataset/campaign_briefs/` is absent. The official pack lists 30 campaign briefs, but the official checkout was unavailable, so individual brief filenames could not be verified.
- `dataset/media/` is absent. The ad catalog references 88 distinct non-empty media file paths, all missing here:

- `media/amazon/grocery-feeding-a-household-1075967455322605.mp4`
- `media/amazon/grocery-fiber-staples-1651592216504856.mp4`
- `media/amul/nashik-scooping-parlour-1931441694681199.jpg`
- `media/amul/parbhani-parlour-1705825387657865.jpg`
- `media/anker-soundcore/aeroclip-open-ear-lifestyle-preview-1018299103893792.jpg`
- `media/anker-soundcore/aeroclip-reviewer-call-clarity-preview-2595000334340609.jpg`
- `media/apple/android-trade-in-1059952120380116.jpg`
- `media/apple/iphone-trade-in-1446205074020714.jpg`
- `media/att/bring-your-phone-still-1448495016928983.jpg`
- `media/att/bring-your-phone-video-1001434886017838.mp4`
- `media/barnes-and-noble/calico-critters-country-home-1589523562945412.mp4`
- `media/barnes-and-noble/calico-critters-cozy-cottage-1540755104503237.mp4`
- `media/best-buy/garmin-holiday-smartwatch-gift-2496253980905304.jpg`
- `media/bose/coastal-quietcomfort-headphones-4530401040552792.mp4`
- `media/bose/coastal-sport-open-earbuds-2400310990780695.jpg`
- `media/cadbury/secret-santa-jeff-15s-1869056634436699.mp4`
- `media/cadbury/secret-santa-jeff-6s-1654608049659933.mp4`
- `media/cadbury/secret-santa-shushing-santa-10s-4489686971290814.mp4`
- `media/chagee/tiramisu-teas-1-1714832280077078-01.jpg`
- `media/chagee/tiramisu-teas-1-1714832280077078-02.jpg`
- `media/chagee/tiramisu-teas-1-1714832280077078-03.jpg`
- `media/chagee/tiramisu-teas-2-1891550318706123-01.jpg`
- `media/chagee/tiramisu-teas-2-1891550318706123-02.jpg`
- `media/chagee/tiramisu-teas-2-1891550318706123-03.jpg`
- `media/cursor/demo-first-review-1533986461599660.mp4`
- `media/cursor/review-agent-work-faster-1594766782215046.mp4`
- `media/dailyobjects/stack-leatherette-camera-control-1737526587462512.mp4`
- `media/dailyobjects/stack-leatherette-fit-and-finish-2566306807184176-01.jpg`
- `media/dailyobjects/stack-leatherette-fit-and-finish-2566306807184176-02.jpg`
- `media/dailyobjects/stack-leatherette-fit-and-finish-2566306807184176-03.jpg`
- `media/dailyobjects/stack-leatherette-fit-and-finish-2566306807184176-04.jpg`
- `media/dailyobjects/stack-leatherette-fit-and-finish-2566306807184176-05.jpg`
- `media/dailyobjects/stack-leatherette-fit-and-finish-2566306807184176-06.jpg`
- `media/dailyobjects/stack-leatherette-fit-and-finish-2566306807184176-07.jpg`
- `media/dailyobjects/stack-leatherette-fit-and-finish-2566306807184176-08.jpg`
- `media/draftkings/battle-royale-app-1697032385453118.jpg`
- `media/draftkings/football-season-app-1321092556798997.jpg`
- `media/dunkin/app-linked-breakfast-bundle-preview-3066598337020872.jpg`
- `media/flipkart/apparel-first-order-2747340085716616.jpg`
- `media/flipkart/pet-accessory-first-order-4829636330599991.jpg`
- `media/ford-pro-uk/e-transit-custom-grant-1446723580690528.jpg`
- `media/ford-pro-uk/ranger-72-hour-test-drive-1346224535237521.jpg`
- `media/github/automate-release-notes-1123269653856922.mp4`
- `media/github/one-patch-every-repo-1029248403561261.mp4`
- `media/gong-cha-vietnam/mint-series-drinks-preview-1803877917548951.jpg`
- `media/google-pixel/hilight-messaging-feature-preview-1961730711459941.jpg`
- `media/hersheys/creme-bars-15s-1419606686685883.mp4`
- `media/hersheys/creme-bars-6s-1071196952278470.mp4`
- `media/ikea/free-kit-family-context-1336231831609815.jpg`
- `media/ikea/wall-anchoring-dresser-1642332730796213.jpg`
- `media/ikea/wall-anchoring-family-safety-1471885648118788-preview-1642332730796213.jpg`
- `media/ikea/wall-anchoring-general-959169843241535-preview-1881889356124209.jpg`
- `media/jbl/soundgear-sisters-getaway-1148597707925628.mp4`
- `media/jbl/soundgear-sisters-training-1022795287549995.mp4`
- `media/lindt/christmas-gifts-delivered-1155160400293009.jpg`
- `media/linkedin/designed-to-work-1117316390974202.jpg`
- `media/linkedin/views-without-conversions-1132163459198338.jpg`
- `media/lovable/tools-that-fit-15s-2671352843267916.mp4`
- `media/lovable/tools-that-fit-35s-1553684446562893.mp4`
- `media/meesho/first-order-offer-953573607005202.jpg`
- `media/meesho/returning-shopper-offer-1452758810354364.jpg`
- `media/new-balance/holiday-footwear-in-store-29554070647538336.jpg`
- `media/nike/air-monarch-on-and-off-field-1362780035846833.jpg`
- `media/nike/air-monarch-work-3422506447952881.jpg`
- `media/nvidia/ai-factory-build-1713723466935127.jpg`
- `media/nvidia/ai-factory-roi-1124811817134233.jpg`
- `media/postman/api-platform-finserv-guide-4126846444292440.jpg`
- `media/postman/api-platform-guide-908447204974668.jpg`
- `media/puma/app-early-access-1829335934289583.jpg`
- `media/puma/app-exclusive-drops-1080446293931056.jpg`
- `media/ramp/ai-cost-ownership-2699190287187759.jpg`
- `media/ramp/ai-spend-visibility-29895819873336825.jpg`
- `media/red-bull/festive-plans-1-1141689365129194.mp4`
- `media/red-bull/festive-plans-2-4732549503647523.mp4`
- `media/renault/discover-kangoo-28046608111677272.jpg`
- `media/renault/kangoo-electric-test-drive-958576530566999.jpg`
- `media/samsung/fold8-keep-group-chats-1127073049896464.mp4`
- `media/samsung/fold8-quick-share-2640137879781161.mp4`
- `media/square/merchant-payment-setup-1430259711995845.jpg`
- `media/square/stored-card-invoice-workflow-1035355455972728.jpg`
- `media/starbucks/payment-and-rewards-1154833236943632.mp4`
- `media/starbucks/scheduled-pickup-1094349916323568.mp4`
- `media/stripe/get-paid-without-code-956203527035969.mp4`
- `media/stripe/share-a-payment-link-1683921193299585.mp4`
- `media/target/airpods-max-product-still-1136690552479592.jpg`
- `media/target/airpods-max-sound-waves-3648227128660176.jpg`
- `media/target/apple-holiday-assortment-1332346628909092.jpg`
- `media/target/apple-watch-series-12-1413050974101019.jpg`

## Settled evidence available by request cutoffs

- `outcome_reports.sqlite`: 4,571 rows; 62 rows have a non-null `settles_on`, and **0** of those have a non-null qualifying `count`.
- `secondary_reports.sqlite`: 2,193 rows; 77 rows have a non-null `settles_on`, and **0** of those have both a usable numerator and denominator.
- Accordingly, the scored run has no supported settled primary-plus-secondary candidate by `as_of`. The output leaves all budgets unallocated. This is an evidence-insufficient outcome, not a zero-outcome claim or benchmark-accuracy score.
- The planner did not read `sample_output.csv` as operational evidence. Missing media prevented visual/audio inspections and no such claims are made.
