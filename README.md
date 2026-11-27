Rapid Knowledge Intelligence is a research literature analysis and study workspace built with FastAPI, Streamlit, SQLite, FastEmbed (BAAI/bge-small-en-v1.5), scikit-learn, NetworkX, Plotly, PyVis, and the Google GenAI SDK. Every research project stays strictly isolated by research ID so uploaded PDFs, topic clusters, relationship graphs, reading priorities, page-grounded answers, and source-verified quizzes never mix across projects.

What It Does

Isolated Research Workspaces: You can create, search, rename, and delete separate research projects. Each project keeps its own papers, analytics, saved questions, quiz sessions, and evaluation logs.

High-Speed Parallel PDF Ingestion: When you upload PDFs, the backend extracts selectable text with page markers like [Page 1], generates structured research cards covering key takeaways, problem statements, objectives, methods, datasets, results, limitations, future scope, key concepts, prior work links, challenges, and page-indexed evidence quotes, skips duplicate files using SHA-256 hashes, computes embeddings in batches, and runs up to 8 concurrent workers so larger collections process much faster.

Research Landscape and Knowledge Connections: Papers are embedded into vectors and grouped into topic clusters using K-Means, projected onto two dimensions with PCA, scored for authority using PageRank alongside neighbor similarity and recency, and connected in an interactive network showing builds on, contradicts, and related topic links.

Prioritize Papers: Given your research objective, the system ranks papers into Read First and Explore Later using a blend of goal relevance, graph centrality, and publication recency, with an optional diversity setting to avoid repetitive reading.

Page-Grounded Research Assistant: Questions are matched against real [Page N] passages from your active project's analysed PDFs. If similarity is too low, it says there is not enough evidence in your uploaded papers instead of making things up, and it verifies cited paper titles and quotes against the project's text.

Source-Validated Quizzes: Quizzes are generated from analysed PDFs in the active project, test findings, methods, cross-paper links, limitations or disagreements, and scenario applications, check supporting papers and quotes against the extracted PDF text, save sessions to SQLite, and notify you if new papers were added after the quiz was created.

High-Contrast Study Interface: Styled with a light base theme in .streamlit/config.toml and custom CSS using Warm Ivory (#F7F6F2), Midnight Navy (#17243A), Indigo Blue (#5269D8), Soft Periwinkle (#A7B8E8), Sage (#DDE9E1), Sand (#E9E3D9), and White (#FFFFFF) so buttons, labels, dropdowns, quiz options, and cards stay legible.

Project Layout

knowledge graph1/
.streamlit/
config.toml      Light theme and default palette settings for Streamlit
.env                 Local environment file holding GEMINI_API_KEY
app.py               Streamlit user interface and workspace pages
backend.py           FastAPI server, SQLite database setup, embeddings, graph, and AI endpoints
research.db          SQLite database created automatically when the backend starts

How to Set Up and Run Locally

Add your Gemini API key
Create or edit a .env file inside C:\Users\ADMIN\OneDrive\Desktop\knowledge graph1 with this line:

GEMINI_API_KEY=your_gemini_api_key_here

Install the required Python libraries
Open PowerShell in C:\Users\ADMIN\OneDrive\Desktop\knowledge graph1 and run:

py -m pip install -U fastapi uvicorn streamlit requests pypdf google-genai fastembed numpy pandas scikit-learn networkx plotly pyvis rapidfuzz pydantic

Start the backend server
In your first terminal window, run:

cd "C:\Users\ADMIN\OneDrive\Desktop\knowledge graph1"
py -m uvicorn backend:app --reload

The API starts on http://127.0.0.1:8000 and sets up research.db automatically.

Start the Streamlit frontend
In a second terminal window, run:

cd "C:\Users\ADMIN\OneDrive\Desktop\knowledge graph1"
py -m streamlit run app.py

Then open http://localhost:8501 in your browser.

Backend Endpoints

GET /projects — Lists all research projects along with total uploaded paper counts and analysed counts.

POST /projects — Creates a new research project workspace.

PUT /projects/{research_id} — Updates a project's name, description, or research objective.

DELETE /projects/{research_id} — Deletes a project and all of its papers, edges, saved queries, quizzes, and evaluation records.

GET /projects/{research_id}/workspace — Returns project details, papers, topic clusters, relationship edges, recent saved questions, and the latest quiz session.

POST /projects/{research_id}/upload_batch_fast — Processes uploaded PDFs in parallel, builds structured cards and embeddings, stores records, and refreshes project analytics.

POST /projects/{research_id}/refresh — Recomputes clusters, PCA coordinates, graph edges, and authority rankings for the project.

POST /projects/{research_id}/prioritize — Ranks project papers into read_first and explore_later lists for a given research goal.

POST /projects/{research_id}/ask — Retrieves matching PDF page passages and returns a citation-checked answer with comparison rows and quotes.

POST /projects/{research_id}/quiz — Generates and source-validates a comprehension quiz from the project's analysed papers.

POST /projects/{research_id}/evaluations and GET /projects/{research_id}/evaluations — Saves and retrieves study or workload evaluation records for the project.
