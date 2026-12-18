const state = {
  references: [],
  questioned: [],
  documentFile: null,
  preview: null,
  roi: null,
  compareRef: null,
  compareQ: null,
  metaFile: null,
  reports: {},
};

const $ = (id) => document.getElementById(id);

function text(node, value) {
  node.textContent = value == null ? "" : String(value);
}

function el(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value != null) node.textContent = String(value);
  return node;
}

function num(value) {
  if (value == null || Number.isNaN(value)) return "—";
  if (typeof value === "number") {
    const rounded = Math.round(value * 1000) / 1000;
    return String(rounded);
  }
  return String(value);
}

async function post(url, body) {
  const response = await fetch(url, { method: "POST", body: body || null });
  let data = {};
  try {
    data = await response.json();
  } catch (_err) {
    data = {};
  }
  if (!response.ok) {
    throw new Error(data.error || "The request failed.");
  }
  return data;
}

function showError(container, error) {
  container.replaceChildren(el("p", "error", error.message || "The request failed."));
}

function downloads(container, report, stem) {
  const row = el("div", "actions");
  const jsonButton = el("button", "download", "Download JSON");
  jsonButton.type = "button";
  jsonButton.addEventListener("click", () => {
    const copy = Object.assign({}, report);
    delete copy.report_html;
    download(stem + ".json", JSON.stringify(copy, null, 2), "application/json");
  });
  const htmlButton = el("button", "download", "Download HTML report");
  htmlButton.type = "button";
  htmlButton.addEventListener("click", () => {
    download(stem + ".html", report.report_html || "", "text/html");
  });
  row.append(jsonButton, htmlButton);
  container.append(row);
}

function download(filename, contents, type) {
  const blob = new Blob([contents], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function notices(container, report) {
  if (report.fixture) {
    container.append(el("p", "callout", "This result uses a synthetic fixture, not a real person’s document."));
  }
  (report.notices || []).forEach((note) => container.append(el("p", "note", note)));
}

function renderVerification(container, report) {
  container.replaceChildren();
  notices(container, report);
  const data = report.verification || {};
  container.append(el("h3", null, "Result"));
  container.append(el("p", null, "Backend: " + (data.backend || "unknown") + ". " + (data.backend_detail || "")));
  (data.questioned || []).forEach((item) => {
    const screening = item.screening || {};
    const tone = screening.label === "beyond_reference_spread"
      ? "beyond"
      : screening.label === "within_reference_spread"
        ? "within"
        : "";
    const line = el("p", null, "");
    line.append(
      el("strong", tone, (item.name || "Questioned crop") + ": " + (screening.label || "unscored")),
      document.createTextNode(screening.text ? " " + screening.text : ""),
    );
    container.append(line);
  });
  const spread = data.reference_spread && data.reference_spread.euclidean;
  const table = document.createElement("table");
  table.append(rowHead(["", "Min", "Mean", "Max"]));
  if (spread) {
    table.append(rowCells(["Reference-to-reference Euclidean", num(spread.min), num(spread.mean), num(spread.max)]));
  } else {
    table.append(rowCells(["Reference-to-reference Euclidean", "—", "—", "—"]));
  }
  container.append(table);
  const questions = document.createElement("table");
  questions.append(rowHead(["Questioned", "Nearest reference", "Euclidean", "Cosine", "Screening"]));
  (data.questioned || []).forEach((item) => {
    const screening = item.screening || {};
    const tr = document.createElement("tr");
    [item.name, item.nearest_reference || "—", num(item.euclidean_nearest), num(item.cosine_nearest)].forEach((value) => {
      tr.append(el("td", null, value));
    });
    const cell = document.createElement("td");
    const tone = screening.label === "beyond_reference_spread"
      ? "beyond"
      : screening.label === "within_reference_spread"
        ? "within"
        : "";
    const label = el("strong", tone, screening.label || "");
    cell.append(label, document.createTextNode(" " + (screening.text || "")));
    tr.append(cell);
    questions.append(tr);
  });
  container.append(questions);
  downloads(container, report, "signature-comparison");
}

function renderDocument(container, report) {
  container.replaceChildren();
  notices(container, report);
  const data = report.document || {};
  container.append(el("h3", null, data.filename || "Page"));
  const measurements = (data.consistency && data.consistency.measurements) || {};
  const table = document.createElement("table");
  table.append(rowHead(["Measurement", "Value"]));
  ["delta_e_ab", "noise_ratio", "wavelet_ratio", "ela_ratio", "illumination_offset", "blockiness_gap", "paper_pixels_roi", "paper_pixels_context"].forEach((key) => {
    if (key in measurements) table.append(rowCells([key, num(measurements[key])]));
  });
  container.append(table);
  flags(container, (data.consistency && data.consistency.flags) || []);
  metricTable(container, "Visual condition of this scan", data.page_condition || {});
  if (isBase64(data.ela_png_base64)) {
    container.append(el("h3", null, "Error Level Analysis"));
    const image = document.createElement("img");
    image.className = "ela";
    image.alt = "Error level analysis heatmap, paper tone where the recompression error is low and seal tone where it is high";
    image.src = "data:image/png;base64," + data.ela_png_base64;
    container.append(image);
  }
  if (data.metadata) renderMetadata(container, { metadata: data.metadata, notices: [] }, true);
  downloads(container, report, "page-consistency");
}

function renderComparison(container, report) {
  container.replaceChildren();
  notices(container, report);
  const data = report.comparison || {};
  (data.interpretation || []).forEach((line) => container.append(el("p", null, line)));
  const table = document.createElement("table");
  table.append(rowHead(["Indicator", "Reference", "Questioned", "Questioned minus reference"]));
  Object.keys(data.deltas || {}).forEach((key) => {
    const item = data.deltas[key];
    table.append(rowCells([
      key,
      num(item.reference),
      num(item.questioned),
      num(item.questioned_minus_reference),
    ]));
  });
  container.append(table);
  downloads(container, report, "condition-comparison");
}

function renderMetadata(container, report, nested) {
  if (!nested) container.replaceChildren();
  if (!nested) notices(container, report);
  const meta = report.metadata || {};
  container.append(el("h3", null, "File metadata"));
  container.append(el("p", null, (meta.filename || "") + " · " + (meta.kind || "") + " · " + (meta.size_bytes || "") + " bytes"));
  flags(container, meta.flags || []);
  const pdf = meta.pdf;
  if (pdf) {
    const table = document.createElement("table");
    table.append(rowHead(["PDF field", "Value"]));
    Object.keys(pdf.info || {}).forEach((key) => table.append(rowCells([key, pdf.info[key]])));
    table.append(rowCells(["%%EOF markers", String(pdf.eof_markers)]));
    table.append(rowCells(["/Prev markers", String(pdf.prev_markers)]));
    container.append(table);
  }
  const exif = meta.exif;
  if (exif && exif.tags && Object.keys(exif.tags).length) {
    const table = document.createElement("table");
    table.append(rowHead(["EXIF", "Value"]));
    Object.keys(exif.tags).forEach((key) => table.append(rowCells([key, exif.tags[key]])));
    container.append(table);
  }
  if (!nested) downloads(container, report, "metadata");
}

function flags(container, items) {
  container.append(el("h3", null, "Flags"));
  if (!items.length) {
    container.append(el("p", null, "No flags."));
    return;
  }
  items.forEach((flag) => {
    const tone = flag.severity === "review" ? "review" : flag.severity === "ok" ? "ok" : "info";
    const line = el("p", "flag " + tone);
    line.append(el("strong", null, flag.severity || "info"), document.createTextNode(" · " + (flag.id || "") + ". " + (flag.text || "")));
    container.append(line);
  });
}

function metricTable(container, title, condition) {
  container.append(el("h3", null, title));
  const table = document.createElement("table");
  table.append(rowHead(["Indicator", "Value", "What it describes"]));
  Object.keys(condition).forEach((key) => {
    const item = condition[key];
    if (!item || typeof item !== "object" || !("value" in item)) return;
    table.append(rowCells([key, num(item.value) + (item.unit ? " " + item.unit : ""), item.about || ""]));
  });
  container.append(table);
}

function rowHead(labels) {
  const tr = document.createElement("tr");
  labels.forEach((label) => tr.append(el("th", null, label)));
  return tr;
}

function rowCells(values) {
  const tr = document.createElement("tr");
  values.forEach((value) => tr.append(el("td", null, value)));
  return tr;
}

function isBase64(value) {
  return typeof value === "string" && /^[A-Za-z0-9+/=\s]+$/.test(value) && value.length > 32;
}

function thumbs() {
  const host = $("verify-files");
  host.replaceChildren();
  const add = (file, caption) => {
    const figure = document.createElement("figure");
    const image = document.createElement("img");
    image.alt = "";
    image.src = URL.createObjectURL(file);
    figure.append(image, el("figcaption", null, caption + ": " + file.name));
    host.append(figure);
  };
  state.references.forEach((file) => add(file, "Reference"));
  state.questioned.forEach((file) => add(file, "Questioned"));
}

async function runVerifyUpload() {
  const container = $("verify-results");
  if (!state.references.length || !state.questioned.length) {
    showError(container, new Error("Add at least one genuine reference and one questioned crop."));
    return;
  }
  const body = new FormData();
  state.references.forEach((file) => body.append("references", file));
  state.questioned.forEach((file) => body.append("questioned", file));
  body.append("script", $("script").value);
  body.append("backend", "auto");
  container.replaceChildren(el("p", null, "Comparing…"));
  try {
    renderVerification(container, await post("/api/verify", body));
  } catch (error) {
    showError(container, error);
  }
}

async function runDemo(name, container) {
  container.replaceChildren(el("p", null, "Running the fixture…"));
  try {
    const report = await post("/api/demo/" + name);
    state.reports[name] = report;
    if (report.verification) renderVerification(container, report);
    else if (report.document) renderDocument(container, report);
    else if (report.comparison) renderComparison(container, report);
    else renderMetadata(container, report, false);
  } catch (error) {
    showError(container, error);
  }
}

function currentRoi() {
  const x = $("roi-x").value;
  const y = $("roi-y").value;
  const w = $("roi-w").value;
  const h = $("roi-h").value;
  if ([x, y, w, h].some((value) => value === "")) return null;
  return { x: Number(x), y: Number(y), w: Number(w), h: Number(h) };
}

function setRoi(roi) {
  state.roi = roi;
  $("roi-x").value = roi ? roi.x : "";
  $("roi-y").value = roi ? roi.y : "";
  $("roi-w").value = roi ? roi.w : "";
  $("roi-h").value = roi ? roi.h : "";
  drawPage();
}

function drawPage() {
  const canvas = $("page-canvas");
  const ctx = canvas.getContext("2d");
  const image = state.preview;
  if (!image) {
    canvas.width = 640;
    canvas.height = 360;
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return;
  }
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  ctx.drawImage(image, 0, 0);
  const roi = currentRoi();
  if (!roi) return;
  ctx.strokeStyle = "#1f4d45";
  ctx.lineWidth = Math.max(2, Math.round(canvas.width / 400));
  ctx.strokeRect(roi.x, roi.y, roi.w, roi.h);
}

function pointerRoi(event) {
  const canvas = $("page-canvas");
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * (canvas.width / rect.width);
  const y = (event.clientY - rect.top) * (canvas.height / rect.height);
  return { x: Math.round(x), y: Math.round(y) };
}

async function refreshPreview(file) {
  state.documentFile = file;
  const body = new FormData();
  body.append("file", file);
  body.append("page", "0");
  const preview = await post("/api/render", body);
  await new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("The preview could not be shown."));
    if (!isBase64(preview.preview_jpeg_base64)) {
      reject(new Error("The preview was not a usable image."));
      return;
    }
    image.src = "data:image/jpeg;base64," + preview.preview_jpeg_base64;
    state.preview = image;
  });
  setRoi(preview.suggested_roi);
  text($("viewer-note"), preview.note + (preview.suggested_roi ? " A box was suggested." : " Draw a box around the signature."));
}

async function runDocument() {
  const container = $("document-results");
  if (!state.documentFile) {
    showError(container, new Error("Open a page first."));
    return;
  }
  const roi = currentRoi();
  if (!roi || roi.w < 8 || roi.h < 8) {
    showError(container, new Error("Draw a box at least 8 by 8 pixels, including some paper around the ink."));
    return;
  }
  const body = new FormData();
  body.append("file", state.documentFile);
  body.append("page", "0");
  body.append("coordinate_space", "preview");
  body.append("x", String(roi.x));
  body.append("y", String(roi.y));
  body.append("w", String(roi.w));
  body.append("h", String(roi.h));
  container.replaceChildren(el("p", null, "Comparing the region with the page…"));
  try {
    renderDocument(container, await post("/api/document", body));
  } catch (error) {
    showError(container, error);
  }
}

function bindTabs() {
  document.querySelectorAll(".tabs button").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".tabs button").forEach((item) => item.setAttribute("aria-pressed", "false"));
      document.querySelectorAll(".panel").forEach((panel) => panel.classList.remove("active"));
      button.setAttribute("aria-pressed", "true");
      $("panel-" + button.dataset.panel).classList.add("active");
    });
  });
}

function bindCanvas() {
  const canvas = $("page-canvas");
  let drag = null;
  canvas.addEventListener("pointerdown", (event) => {
    if (!state.preview) return;
    canvas.setPointerCapture(event.pointerId);
    const point = pointerRoi(event);
    drag = point;
    setRoi({ x: point.x, y: point.y, w: 1, h: 1 });
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!drag) return;
    const point = pointerRoi(event);
    const x = Math.min(drag.x, point.x);
    const y = Math.min(drag.y, point.y);
    setRoi({ x, y, w: Math.abs(point.x - drag.x), h: Math.abs(point.y - drag.y) });
  });
  canvas.addEventListener("pointerup", () => { drag = null; });
  ["roi-x", "roi-y", "roi-w", "roi-h"].forEach((id) => $(id).addEventListener("input", drawPage));
}

async function loadSample(relpath, filename) {
  if (relpath.includes("..") || relpath.startsWith("/")) {
    throw new Error("That sample path is not available.");
  }
  const response = await fetch("/samples/" + relpath);
  if (!response.ok) throw new Error("The sample file is not available.");
  const blob = await response.blob();
  return new File([blob], filename, { type: blob.type || "application/octet-stream" });
}

async function boot() {
  bindTabs();
  bindCanvas();
  try {
    const status = await fetch("/api/status").then((response) => response.json());
    const backend = status.backend || {};
    text($("status"), "Feature backend: " + (backend.active || "unknown") + ". " + (backend.detail || ""));
    text($("footer-disclaimer"), status.disclaimer || "");
    text($("condition-note"), status.condition_disclaimer || "");
  } catch (error) {
    text($("status"), error.message);
  }
  $("ref-files").addEventListener("change", (event) => {
    state.references = Array.from(event.target.files || []);
    thumbs();
  });
  $("q-files").addEventListener("change", (event) => {
    state.questioned = Array.from(event.target.files || []);
    thumbs();
  });
  $("run-verify").addEventListener("click", runVerifyUpload);
  $("demo-same").addEventListener("click", () => runDemo("same-writer", $("verify-results")));
  $("demo-other").addEventListener("click", () => runDemo("other-writer", $("verify-results")));
  $("demo-arabic").addEventListener("click", () => {
    $("script").value = "arabic";
    runDemo("arabic-notice", $("verify-results"));
  });
  $("demo-spliced").addEventListener("click", () => runDemo("spliced", $("document-results")));
  $("demo-consistent").addEventListener("click", () => runDemo("consistent", $("document-results")));
  $("load-spliced").addEventListener("click", async () => {
    try {
      const file = await loadSample("documents/spliced.png", "spliced.png");
      await refreshPreview(file);
    } catch (error) {
      showError($("document-results"), error);
    }
  });
  $("doc-file").addEventListener("change", async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    try {
      await refreshPreview(file);
    } catch (error) {
      showError($("document-results"), error);
    }
  });
  $("run-document").addEventListener("click", runDocument);
  $("demo-condition").addEventListener("click", () => runDemo("condition", $("compare-results")));
  $("cmp-ref").addEventListener("change", (event) => { state.compareRef = event.target.files && event.target.files[0]; });
  $("cmp-q").addEventListener("change", (event) => { state.compareQ = event.target.files && event.target.files[0]; });
  $("run-compare").addEventListener("click", async () => {
    const container = $("compare-results");
    if (!state.compareRef || !state.compareQ) {
      showError(container, new Error("Choose both scans."));
      return;
    }
    const body = new FormData();
    body.append("reference", state.compareRef);
    body.append("questioned", state.compareQ);
    container.replaceChildren(el("p", null, "Comparing…"));
    try {
      renderComparison(container, await post("/api/compare", body));
    } catch (error) {
      showError(container, error);
    }
  });
  $("demo-pdf").addEventListener("click", () => runDemo("pdf", $("meta-results")));
  $("demo-exif").addEventListener("click", () => runDemo("exif", $("meta-results")));
  $("meta-file").addEventListener("change", (event) => { state.metaFile = event.target.files && event.target.files[0]; });
  $("run-meta").addEventListener("click", async () => {
    const container = $("meta-results");
    if (!state.metaFile) {
      showError(container, new Error("Choose a file."));
      return;
    }
    const body = new FormData();
    body.append("file", state.metaFile);
    container.replaceChildren(el("p", null, "Reading metadata…"));
    try {
      renderMetadata(container, await post("/api/metadata", body), false);
    } catch (error) {
      showError(container, error);
    }
  });
}

boot();
