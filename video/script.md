# Demo video script

`python video/make_video.py` films the real page and writes
`video/out/unsoldzero-demo.mp4` (1920x1080, 30 fps, about 2:40). Numbers in the captions
and the narration are read from the page and from `docs/data/results.json` while filming,
so they always match what is on screen.

Narration is synthetic speech: Piper with the LibriTTS voice (CC BY 4.0), added when
`UZ_VOICE` points to the voice file. Numbers are spelled out for the voice (`num2words`);
the captions keep the digits. Without `UZ_VOICE` the script writes the same video with
captions only. `video/make_shots.py` writes the screenshots in `media/`.

The speaker (`UZ_SPEAKER`, default 444) and pace (`UZ_PACE`, default 0.85) were chosen by
machine, not by ear: 61 of the voice's 904 speakers read parts of the script, an offline
recogniser (PocketSphinx) transcribed them, and this speaker was understood best. With
`UZ_TAKES=5` every line is spoken five times and the take the recogniser understands best
is kept. Listen to the result before publishing it.

| scene | narration, as generated for the current data |
|---|---|
| 01-waste | Every evening, shops throw away fresh food they ordered and never sold. The world wasted 1.05 billion tonnes of food in 2022. 131 million tonnes of that was in retail. |
| 02-why | Most stores order from last week's sales. But when a shelf runs empty, the till stops counting, while customers keep coming. In the data used here, that happened on 44% of product days. |
| 03-hidden | Here is a real product on a real day. It sold out at 12 o'clock. The till recorded 6.4 units, but estimated demand was 11.1. 42% of that day's demand is missing from the sales record. |
| 04-how | UnsoldZero does three things. It estimates the demand that sold-out days hide. It predicts the range of tomorrow's demand for every product. And it orders just enough to serve the share of demand you choose. |
| 05-order | This is tomorrow's order sheet for a real store the model has never seen. You choose how much demand to serve, or let your costs decide. Both columns are held to the same availability. That day, the seven day rule left 101.4 units unsold. UnsoldZero left 56.4. |
| 06-replay | Replaying the store's evaluation week against two store rules, all three ways of ordering served 93.5% of demand. UnsoldZero left 34% less unsold than the better rule. Over the last 28 days, 35% less. |
| 07-measured | Across 898 stores and more than 331 thousand store product days, UnsoldZero left 29.9% less unsold than the strongest baseline. On 179 stores it had never seen, with no store or product identifiers, 29.0%. On days with no stockout, where nothing had to be estimated, 24.2%. These are real store records, not synthetic data. |
| 08-yours | There is no hardware and no integration. A file of daily sales is enough, and it never leaves the browser. |
| 09-close | These results replay real demand records with different orders. They are not a field trial. The code is open, and every number can be reproduced. UnsoldZero. Order what will sell tomorrow. |
