// Builds docs/submission/Voyage_Analytics_MLOps_Screenshots.docx: the brief's "document with screenshots of
// each MLOps stage" (no installation steps). Landscape A4 so wide screenshots stay readable; it converts
// cleanly to Google Docs.
//
//   cd docs/submission ; npm install docx@9 ; node build_doc.js
//
// Every image is a real capture of the running system, taken by capture.py (browser pages) and
// terminal_shots.py (command output), both in this folder.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, HeadingLevel, AlignmentType, PageOrientation,
  Footer, PageNumber, ExternalHyperlink, PageBreak, Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType,
} = require("docx");

const ROOT = path.resolve(__dirname, "..", "..");
const SHOTS = path.join(ROOT, "docs", "screenshots");
const IMAGES = path.join(ROOT, "docs", "images");
const OUT = path.join(__dirname, "Voyage_Analytics_MLOps_Screenshots.docx");
const REPO = "https://github.com/techysuman27/voyage-analytics-mlops";
const BLUE = "2A78D6", INK = "0B0B0B", GREY = "52514E";
const MAX_W = 960, MAX_H = 560, FIRST_H = 440;                       // pixels at 96 dpi inside 0.5" margins (landscape A4)

function pngSize(file) {                              // width/height from the PNG header (bytes 16-23)
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20), data: b };
}

function image(file, caption, maxH = MAX_H) {
  const { w, h, data } = pngSize(file);
  const scale = Math.min(MAX_W / w, maxH / h, 1);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data, transformation: { width: Math.round(w * scale), height: Math.round(h * scale) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
      children: [new TextRun({ text: caption, italics: true, size: 19, color: GREY })] }),
  ];
}

const p = (text, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts,
  children: (Array.isArray(text) ? text : [text]).map(t => typeof t === "string" ? new TextRun({ text: t, size: 22 }) : t) });
const b = (text) => new TextRun({ text, bold: true, size: 22 });
const bullet = (parts) => new Paragraph({ bullet: { level: 0 }, spacing: { after: 60 },
  children: (Array.isArray(parts) ? parts : [parts]).map(t => typeof t === "string" ? new TextRun({ text: t, size: 22 }) : t) });
const h1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, spacing: { after: 160 },
  children: [new TextRun({ text, bold: true, size: 34, color: INK })] });
const h2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 200, after: 100 }, keepNext: true,
  children: [new TextRun({ text, bold: true, size: 26, color: BLUE })] });

// One stage = heading, "what it does" text, then the screenshots with captions
const S = (f) => path.join(SHOTS, f);
const stages = [
  {
    title: "1. The system at a glance",
    intro: [
      p("Three models (flight price, gender label, hotel suggestions) go from raw data to a live app. One shared package "
        + "(src/voyage) holds the data rules and feature code, so training, the API, Airflow, the tests and the notebooks all "
        + "build features the same way. MLflow tracks and registers every model; Airflow retrains; Jenkins tests and deploys "
        + "every commit to Kubernetes; the Streamlit app uses the models only through the API."),
    ],
    shots: [[S("00_architecture.png"), "Architecture of the Voyage Analytics MLOps system (docs/images/architecture.svg)", 640]],
  },
  {
    title: "2. Experiment tracking and model registry (MLflow)",
    intro: [
      p("Every training run is recorded in an MLflow tracking server: parameters, metrics, charts and the model itself. "
        + "Candidates are compared on flight-route combinations they never saw in training. The winner must pass a quality "
        + "gate (RMSE at least 50% below the best baseline and no more than 5% worse than the current champion) before it "
        + "is registered as a new version and given the alias \"champion\", which is the version the API serves."),
    ],
    shots: [
      [S("03_mlflow_models.png"), "The model registry: all three models, each with a \"champion\" version", 300],
      [S("01_mlflow_compare_candidates.png"), "The 8 candidates trained by one pipeline run, compared side by side: the log-linear route model has the lowest cross-validated error (RMSE 41.1, MAPE 3.9%); the rate card and mean price are the baselines"],
      [S("02_mlflow_champion_run.png"), "The run that produced champion v3 (triggered by Airflow): test MAE 35.6, RMSE 44.0, R² 0.983, MAPE 3.87%, against 22.0% for the rate-card baseline; tags record the data fingerprint, the split and the gate result"],
      [S("04_mlflow_price_versions.png"), "Versions of the flight price model: v1-v3 passed the quality gate; v4 (a deliberately weak rate-card model sent by Airflow) failed it, so the champion alias stayed on v3"],
    ],
  },
  {
    title: "3. Serving the model: Flask REST API",
    intro: [
      p("A Flask API (served by waitress) loads the champion models at start-up. A client POSTs a flight as JSON; the API "
        + "checks it against the route catalogue, looks up the distance, builds the features with the same function used in "
        + "training, and returns the price with the model version and a request id (about 10 ms per request when measured "
        + "in Phase 5). Requests it cannot price are refused with a clear reason. Separate live and ready checks tell "
        + "Kubernetes when to restart a copy and when to send it traffic."),
    ],
    shots: [
      [S("10_api_health.png"), "Readiness check through the Kubernetes Service: API 1.3.0 with price model v3, gender model v2, recommender v2, and the pod that answered", 300],
      [S("11_api_flight_price.png"), "A price prediction: Recife → Florianópolis, first class, FlyingDrops = 1,391.01 (the real price in the data is 1,434.38, 3% away)"],
      [S("12_api_refusals.png"), "Input validation: a route that doesn't exist and a class the agency doesn't sell are refused with HTTP 422 and the reason, instead of a made-up price"],
    ],
  },
  {
    title: "4. Containerisation: Docker",
    intro: [
      p("The API, the shared feature code and the exported champion models are packaged in one image built on "
        + "python:3.13-slim, with every package pinned to the exact versions that trained the model, a non-root user and "
        + "a built-in health check. Before any deployment the image is smoke-tested; one check proves the container gives "
        + "exactly the same 490 prices as the development PC. Airflow, Jenkins and the Streamlit app run in their own containers."),
    ],
    shots: [
      [S("15_docker_images.png"), "The project's images: voyage-api tagged with each Git commit by Jenkins (git-…), plus the Airflow, Jenkins, CI and Streamlit images. (The two \"local\" images from 7 weeks ago belong to an earlier attempt and are not used.) Below: the running containers"],
    ],
  },
  {
    title: "5. Orchestration and scaling: Kubernetes",
    intro: [
      p("Kubernetes (Docker Desktop) runs two copies of the API behind one Service address, checks each with the readiness "
        + "and liveness probes, replaces failed copies, rolls out new versions without downtime, and scales between 2 and 5 "
        + "copies when CPU passes 60%. With traffic running, deleting a pod, a rolling update and a rollback cost zero failed "
        + "requests out of 8,128; under load the autoscaler went from 2 to 5 pods (+57% throughput, −37% median latency)."),
    ],
    shots: [
      [S("16_k8s_resources.png"), "Deployment (2/2 ready), the two pods, the LoadBalancer Service on port 8080 and the autoscaler (2-5 pods, target 60% CPU); each pod uses about 130 MB"],
      [S("17_k8s_rollouts.png"), "Rollout history: every Jenkins deployment is a recorded revision named after its build and commit, so any of them can be rolled back with one command", 360],
      [path.join(IMAGES, "p7_c01_autoscaling.png"), "Autoscaling under load (Phase 7 load test): pods 2 → 5, throughput up and latency down, back to 2 pods after the load stopped"],
    ],
  },
  {
    title: "6. Automated retraining: Apache Airflow",
    intro: [
      p("A DAG retrains the price model every Sunday at 02:00. It first checks whether the data changed (if not, everything "
        + "else is skipped), validates the data against the contract, trains and evaluates the candidates, and a quality "
        + "gate chooses the branch: promote the new model to champion, or keep the current one. All three paths were run "
        + "and are shown below."),
    ],
    shots: [
      [S("05_airflow_grid.png"), "Grid of the last runs (green = success, pink = skipped): the scheduled run of 29 Nov found no new data and skipped training; the manual runs retrained"],
      [S("06_airflow_graph_promoted.png"), "Forced retrain: the gate passed, so \"promote\" ran (champion v3) and \"keep_champion\" was skipped", 420],
      [S("06b_airflow_graph_rejected.png"), "Weak model sent on purpose: the gate failed, so \"keep_champion\" ran and \"promote\" was skipped; production kept v3", 420],
    ],
  },
  {
    title: "7. CI/CD: Jenkins",
    intro: [
      p("Jenkins (configured entirely as code) checks the repository every 2 minutes. Each new commit runs the pipeline "
        + "defined in the repository's Jenkinsfile: run the unit tests in a clean container, build the API image tagged "
        + "with the commit, smoke-test the image, roll it out on Kubernetes, and verify it through the Service, rolling back "
        + "automatically if anything fails. With a warm cache, commit to verified deployment takes about 73 seconds."),
    ],
    shots: [
      [S("07b_jenkins_stage_view.png"), "Stage view of builds #5-#13, every stage green. (The 12 min average for \"Unit tests\" is inflated by build #4, when the PC went to sleep mid-build.)"],
      [S("07_jenkins_job.png"), "The job: each build lists the commit it built and the image it deployed (#13 = commit 102cf13 → voyage-api:git-102cf13)"],
      [S("08_jenkins_bad_commit_stopped.png"), "The safety net working: build #3 tested a commit that loosened the quality gate. The test of the gate rules failed, so the image was never built or deployed and production kept the previous version"],
    ],
  },
  {
    title: "8. Second model deployed: gender classification",
    intro: [
      p("The classifier reads the letters of the first name (company and age carry no signal in this data). It reaches 53% "
        + "accuracy on three labels against 34% for guessing, and 89% between female and male; the undocumented \"none\" "
        + "label is what holds the score down. It is served by the same API and goes through the same pipeline (MLflow "
        + "registry, Docker image, Jenkins, Kubernetes). Every answer includes probabilities, a confidence flag and its "
        + "limits; names are never logged."),
    ],
    shots: [
      [S("13_api_gender.png"), "Prediction for \"Maria Silva\": female (0.66), confident (top probability above the 0.62 threshold), with the model version and a note on its limits"],
      [S("09b_streamlit_models.png"), "The app's Models tab: the three production models with their test metrics, and a live call to the gender model"],
    ],
  },
  {
    title: "9. Hotel recommendations and the Streamlit app",
    intro: [
      p("The recommender ranks the 9 hotels (one per city) for a traveller by their own past stays, never in the city they "
        + "fly from, within an optional budget. Evaluated on each traveller's last booking, it beats popularity but not a "
        + "random pick by a significant margin, so it was promoted by a recorded human decision as \"your favourites\", not "
        + "as a prediction of the next trip. The Streamlit app holds no models: it calls the API on Kubernetes and turns "
        + "three suggestions into a trip plan with flight prices from the price model."),
    ],
    shots: [
      [S("09_streamlit_plan.png"), "Plan a trip: traveller 0 flying from Recife, 3 nights, economy. Three hotels with the reason (\"you stayed here 7 times\"), round-trip flight prices and the trip total, all from the live API"],
      [S("14_api_hotels.png"), "The same suggestions straight from the API, with the model's stated purpose"],
      [S("09c_streamlit_insights.png"), "Insights tab: bookings and prices per hotel, and the honest result: 39.6% of next hotels were among the 3 shown, against 37.5% for a random pick (difference not significant)"],
    ],
  },
  {
    title: "10. Monitoring",
    intro: [
      p("Every request is logged as one JSON line with a request id, the path, the status and the time taken, so logs can "
        + "be searched and aggregated; the same id is returned to the client. Health checks feed Kubernetes, and MLflow "
        + "keeps the history of every model version and its metrics. Next steps would be a metrics dashboard, drift checks "
        + "on incoming requests and tracking of actual prices and clicked suggestions."),
    ],
    shots: [
      [S("18_k8s_logs.png"), "Request logs from both API pods: successful predictions (200), bad requests (400) and refusals (422). The slow ones (1.6-3.2 s) were the first requests after the PC ran short of memory; the measured median is about 10 ms", 300],
    ],
  },
];

const cover = [
  new Paragraph({ spacing: { before: 1600, after: 200 }, children: [new TextRun({ text: "Voyage Analytics: Integrating MLOps in Travel", bold: true, size: 52, color: INK })] }),
  new Paragraph({ spacing: { after: 400 }, children: [new TextRun({ text: "The MLOps pipeline, stage by stage, in screenshots of the running system", size: 30, color: BLUE })] }),
  p([b("Submitted by: "), "Suman Sadhukhan · Masters in Data Science, AlmaBetter · Module 1 (MLOps) capstone"]),
  p([b("Repository: "), new ExternalHyperlink({ link: REPO, children: [new TextRun({ text: REPO, style: "Hyperlink", size: 22 })] })]),
  p([b("Environment: "), "Windows 11 laptop (4 cores, 7.7 GB RAM), Python 3.13, Docker Desktop with its built-in Kubernetes"]),
  p([b("Captured: "), "1 December 2026. Every image is a real capture of the running services (browser pages via Edge headless, "
     + "command output rendered exactly as printed); nothing was edited."]),
  new Paragraph({ spacing: { before: 300, after: 120 }, children: [b("Contents")] }),
  ...stages.map(s => bullet(s.title)),
];

const children = [...cover];
for (const s of stages) {
  children.push(h1(s.title), ...s.intro);
  // the first screenshot shares its page with the heading and the text, so it gets less height
  s.shots.forEach(([file, caption, maxH], i) => children.push(...image(file, caption, i === 0 ? Math.min(maxH || MAX_H, FIRST_H) : maxH)));
}

const doc = new Document({
  creator: "Suman Sadhukhan",
  title: "Voyage Analytics: MLOps pipeline screenshots",
  styles: { default: { document: { run: { font: "Calibri" } } } },
  sections: [{
    properties: { page: { size: { orientation: PageOrientation.LANDSCAPE, width: 11906, height: 16838 },
                          margin: { top: 720, bottom: 720, left: 720, right: 720 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [
      new TextRun({ text: "Voyage Analytics · MLOps screenshots · page ", size: 16, color: GREY }),
      new TextRun({ children: [PageNumber.CURRENT], size: 16, color: GREY })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then(buf => { fs.writeFileSync(OUT, buf); console.log("written", OUT, (buf.length / 1024 / 1024).toFixed(1), "MB"); });
