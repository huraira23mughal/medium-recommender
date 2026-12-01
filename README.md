# Medium Article Scraper & Recommendation API

This project implements a two-part system for collecting Medium article data and serving topic-based, clap-ranked article recommendations via FastAPI.

## Project Structure

```text
assig3/
├── url_technology.csv      # Input dataset of Medium article URLs
├── scraper.py              # Part A: Resumable & reusable web scraper
├── scrapping_results.csv   # Part A: Scraped article dataset (generated)
├── failed_urls.csv         # Part A: Log of unreachable/failed URLs (generated)
├── recommender.py          # Part B: TF-IDF similarity + clap ranking engine
├── api.py                  # Part B: FastAPI recommendation service + Web UI
├── static/
│   └── index.html          # Part B: Interactive Web UI
├── requirements.txt        # Python dependencies
├── render.yaml             # Render deployment configuration
├── tests/
│   └── test_project.py     # Unit and integration tests
└── README.md               # Documentation
```

---

## Setup

Install dependencies (Python 3.10+):

```bash
pip install -r requirements.txt
```

---

## Part A: Web Scraping (`scraper.py`)

`scraper.py` reads URLs from `url_technology.csv` (or any CSV/TXT file or CLI `--url` flags), extracts article metadata and content using `requests` and `BeautifulSoup`, and saves rows incrementally to `scrapping_results.csv`.

### Extracted Columns
- `url` — Normalized article URL
- `title` — Article title
- `subtitle` — Article subtitle/description
- `text` — Full article text content
- `num_images` — Total number of images in the article
- `image_urls` — Image URLs (`|`-separated)
- `external_links` — Count of links leading outside Medium / the article's domain
- `author_name` — Writer's display name
- `author_url` — Link to the author's Medium profile
- `claps` — Number of claps
- `reading_time` — Estimated reading time in minutes
- `keywords` — Article tags/keywords

### Usage Examples

1. **Scrape the first 15,000 URLs from `url_technology.csv`** (default limit is `15000`):
   ```bash
   python scraper.py
   ```

2. **Scrape a custom limit or all URLs (`--limit 0` = all)**:
   ```bash
   python scraper.py --limit 15000 --workers 16
   python scraper.py --limit 0
   ```

3. **Resume an interrupted run** (automatically skips URLs already saved in `scrapping_results.csv` and `failed_urls.csv`):
   ```bash
   python scraper.py
   ```

4. **Add new URLs in the future** (appends to `scrapping_results.csv`):
   ```bash
   python scraper.py --no-input-file --url "https://medium.com/..." --url "https://towardsdatascience.com/..."
   ```
   Or from a new CSV/TXT file:
   ```bash
   python scraper.py --input new_urls.csv --limit 0
   ```

---

## Part B: Article Recommendation API (`recommender.py` & `api.py`)

The API loads `scrapping_results.csv`, builds a TF-IDF vector index (`scikit-learn`) over article titles, keywords, subtitles, and text, selects articles matching the input topic/keywords, and sorts the similar candidates by `claps` descending to return the **top 10** articles.

### Run Locally

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

- Web UI: `http://127.0.0.1:8000/`
- Interactive Swagger API docs: `http://127.0.0.1:8000/docs`

### API Endpoints

- `GET /` — Interactive Web UI for searching and viewing ranked recommendations.
- `GET /api` — Service metadata and endpoint summary.
- `GET /health` — Check API readiness and indexed article count.
- `GET /recommend?text=How+to+learn+Machine+Learning&keywords=Python,+AI`
- `POST /recommend`
  ```json
  {
    "text": "How to learn Machine Learning?",
    "keywords": "Python, AI, Deep Learning",
    "top_k": 10
  }
  ```

Example response item:
```json
{
  "title": "Introduction to Machine Learning",
  "url": "https://medium.com/...",
  "claps": 12400,
  "similarity_score": 0.4821,
  "author_name": "Jane Doe",
  "reading_time": 6.5,
  "keywords": "Machine Learning, Python, AI"
}
```

---

## Deploying Online (Render / Hugging Face / PythonAnywhere)

### Option 1: Render (Recommended)
1. Push this project (including `scrapping_results.csv`, `requirements.txt`, `render.yaml`, `api.py`, and `recommender.py`) to a GitHub repository. *(Note: if `scrapping_results.csv` exceeds 100 MB, store it via Git LFS or shrink/compress it or download it at startup.)*
2. Sign in to [Render](https://render.com) → **New +** → **Blueprint** (or **Web Service**).
3. Connect your repository. Render reads `render.yaml` automatically, or set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
4. Deploy to receive your public `https://<your-service>.onrender.com` URL.

### Option 2: Hugging Face Spaces
1. Create a new Space with **Docker** or **Gradio/FastAPI** SDK.
2. Run `uvicorn api:app --host 0.0.0.0 --port 7860`.

---

## Running Tests

```bash
python -m pytest -v
```
