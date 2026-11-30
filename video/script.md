# Demo video script

`python video/make_video.py` films the real page and writes
`video/out/unsoldzero-demo.mp4` (1920x1080, 30 fps, about 2:05, no sound). Numbers in the
captions are read from the page and from `docs/data/results.json` while filming, so they
always match what is on screen. The lines below can be read as narration.

| scene | on screen | line |
|---|---|---|
| 1 | title card | Every evening, shops bin fresh food they ordered and never sold. The world wasted 1.05 billion tonnes of food in 2022, 131 million tonnes of it in retail. |
| 2 | card | Most stores order from last week's sales. But when a shelf runs empty, the till stops counting while people keep coming. In this data that happened on 44% of product-days. |
| 3 | sold-out day playback | A real product on a real day. It sold out at noon. The till recorded 6.4 units; demand was about 11.1. 42% of that day's demand is missing from the sales record. |
| 4 | card | UnsoldZero estimates the demand that sold-out days hide, predicts the range of tomorrow's demand for every product, and orders just enough to serve the share of demand you choose. |
| 5 | order sheet | This is tomorrow's order sheet for a store the model has never seen. Choose how much demand to serve; both columns are held to the same availability. Yellow marks what each way of ordering left unsold. |
| 6 | store replay | Over the evaluation week both served the same share of demand, and UnsoldZero left 37% less unsold. Over the last 28 days, 39% less. |
| 7 | results table | Across 898 stores and 331,843 store-product-days: 29.9% less unsold than the strongest baseline. On 179 stores the model never saw, with no store or product ids: 29.0%. |
| 8 | upload | No hardware, no integration. A CSV of daily sales is enough, and it stays in the browser. |
| 9 | closing card | These results replay real demand records with different orders; they are not a field trial. Open source, every number reproducible. Order what will sell tomorrow. |
