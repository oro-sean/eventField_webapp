# eventField

Turns an Expedition log into an RRP daysail event file. It finds each start
gun, mark rounding and finish, lets you check and correct them on a map and a
timeline, pick sails and manual entries for each race, and downloads the XML
for RRP.

## Run it

On any machine with Docker (Linux x86 or a Mac with Apple silicon):

```sh
git clone https://github.com/oro-sean/eventfield_webapp.git
cd eventfield_webapp
docker compose up -d --build
```

Then open http://localhost:8501 (or `http://<machine-name>:8501` from another
computer on your network). `docker compose down` stops it. After pulling new
code, run `docker compose up -d --build` again.

If port 8501 is already in use, put `EVENTFIELD_PORT=8502` (or any free port)
in a `.env` file next to `docker-compose.yml` before starting it.

Once CI has published the image to GHCR you can skip the build:
`docker login ghcr.io` with a GitHub token that can read packages, then
`docker compose pull && docker compose up -d`.

Without Docker:

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

## Using it

1. Upload an Expedition CSV log and, optionally, your RRP config XML (sails
   and manual-entry variables come from it). The sidebar has a sample day to
   try it with.
2. Pick the leg detection method:
   - **True wind angle** (default): a change from upwind to downwind is a top
     mark, and back is a bottom mark. The race ends at the first leg that is
     reaching, stopped, or not heading to or from the start line; the finish
     is where that last leg got closest to (downwind) or furthest from
     (upwind) the line. Turn off "Legs run to and from the start line" in
     Advanced settings for courses that don't start at the bottom.
   - **Distance from line**: the original method. Marks are the furthest and
     closest points to the middle of the start line.

   Set "Legs per race" if every race had the same number of legs.
3. Check each race tab. Edit, add or delete events in the table; the map and
   timeline update. Recalls (another gun within 30 minutes) are left out of
   the export by default.
4. Set sails and manual entries per race ("Same as previous race" carries
   them forward), then download the event file from the Export tab.

The log needs Expedition's start timer (`TmToGun`), the line ends
(`Port lat/lon`, `Stbd lat/lon`) and GPS position. TWA and BSP are needed
for the true wind angle method.

## Layout

- `eventfield/`: log loading, start and leg detection, RRP config parsing,
  XML export and plots. No Streamlit code, so it can be used from scripts.
- `app.py`: the Streamlit GUI.
- `tests/`: regression tests on `sample_data/`.
