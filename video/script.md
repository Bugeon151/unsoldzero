# Demo video script

`python video/make_video.py` films the real page and writes
`video/out/unsoldzero-demo.mp4` (1920x1080, 30 fps, about 2:15). Numbers in the captions
and the narration are read from the page and from `docs/data/results.json` while filming,
so they always match what is on screen.

Narration is synthetic speech: Piper with the LibriTTS voice (CC BY 4.0), added when
`UZ_VOICE` points to the voice file. Without it the script writes the same video with
captions only. `video/make_shots.py` writes the screenshots in `media/`.

| scene | narration, as generated for the current data |
|---|---|
| 01-waste | Every evening, shops throw away fresh food they ordered and never sold. The world wasted 1.05 billion tonnes of food in 2022. 131 million tonnes of that was in retail. |
| 02-why | Most stores order from last week's sales. But when a shelf runs empty, the till stops counting, while customers keep coming. In the data used here, that happened on 44% of product days. |
| 03-hidden | Here is a real product on a real day. It sold out at 12 o'clock. The till recorded 6.4 units, but estimated demand was 11.1. 42% of that day's demand is missing from the sales record. |
| 04-how | UnsoldZero does three things. It estimates the demand that sold-out days hide. It predicts the range of tomorrow's demand for every product. And it orders just enough to serve the share of demand you choose. |
| 05-order | This is tomorrow's order sheet for a real store the model has never seen. You choose how much demand to serve, or let your costs decide. Both columns are held to the same availability. That day, the seven day rule left 101.4 units unsold. UnsoldZero left 56.4. |
| 06-replay | Replaying the store's evaluation week, both ways of ordering served 93.5% of demand. UnsoldZero left 37% less unsold. Over the last 28 days, 39% less. |
| 07-measured | Across 898 stores and 331,843 store product days, UnsoldZero left 29.9% less unsold than the strongest baseline. On 179 stores it had never seen, with no store or product identifiers, 29.0%. These are real store records, not synthetic data. |
| 08-yours | There is no hardware and no integration. A file of daily sales is enough, and it never leaves the browser. |
| 09-close | These results replay real demand records with different orders. They are not a field trial. The code is open, and every number can be reproduced. UnsoldZero. Order what will sell tomorrow. |
