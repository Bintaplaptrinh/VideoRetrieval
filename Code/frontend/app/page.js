"use client";

import { useEffect, useMemo, useRef, useState } from "react";

function nearestFrame(data, second) {
  const frames = data?.analyzed_frames || [];
  if (!frames.length) return null;

  const closest = frames.reduce((current, frame) =>
    Math.abs(frame.second - second) < Math.abs(current.second - second) ? frame : current
  );
  const tolerance = Math.max(Number(data.sample_step || 1) / 2 + 0.05, 0.15);
  return Math.abs(closest.second - second) <= tolerance ? closest : null;
}

function matchesResult(detection, frameSecond, result) {
  return (
    Number(detection.detection_index) === Number(result.detection_index) &&
    Number(frameSecond) === Number(result.second)
  );
}

function MomentViewer({ data, result, onClose }) {
  const videoRef = useRef(null);
  const [showAll, setShowAll] = useState(false);
  const [currentTime, setCurrentTime] = useState(Number(result.second));
  const [videoSize, setVideoSize] = useState(null);

  useEffect(() => {
    setShowAll(false);
    setCurrentTime(Number(result.second));
    const video = videoRef.current;
    if (video && video.readyState >= 1) {
      video.pause();
      video.currentTime = Number(result.second);
    }
  }, [result]);

  const frame = useMemo(() => {
    const tolerance = Math.max(Number(data.sample_step || 1) / 2 + 0.05, 0.15);
    if (!showAll) {
      return Math.abs(Number(result.second) - currentTime) <= tolerance
        ? { second: Number(result.second), detections: [result] }
        : null;
    }
    return nearestFrame(data, currentTime);
  }, [currentTime, data, result, showAll]);

  const aspectRatio = videoSize ? `${videoSize.width} / ${videoSize.height}` : "16 / 9";
  const displayedDetections = frame?.detections || [];

  function handleMetadata(event) {
    const video = event.currentTarget;
    setVideoSize({ width: video.videoWidth, height: video.videoHeight });
    video.currentTime = Number(result.second);
    setCurrentTime(Number(result.second));
    video.pause();
  }

  return (
    <section className="moment-viewer" aria-label="Detected moment viewer">
      <div className="viewer-head">
        <div>
          <h2>
            {result.label} detected at {Number(result.second).toFixed(2)}s
          </h2>
          <p>Green marks the selected match. Other detections are amber.</p>
        </div>
        <button className="secondary-button" type="button" onClick={onClose}>
          Close
        </button>
      </div>

      <div className="moment-stage" style={{ aspectRatio }}>
        <video
          ref={videoRef}
          src={data.video_url}
          controls
          preload="metadata"
          onLoadedMetadata={handleMetadata}
          onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
          onSeeked={(event) => setCurrentTime(event.currentTarget.currentTime)}
        />
        <div className="detection-overlay" aria-hidden="true">
          {videoSize &&
            displayedDetections.map((detection) => {
              const [left, top, right, bottom] = detection.box;
              const selected = matchesResult(detection, frame.second, result);
              return (
                <div
                  key={`${frame.second}-${detection.detection_index}`}
                  className={`detection-box ${selected ? "selected" : ""}`}
                  style={{
                    left: `${(left / videoSize.width) * 100}%`,
                    top: `${(top / videoSize.height) * 100}%`,
                    width: `${((right - left) / videoSize.width) * 100}%`,
                    height: `${((bottom - top) / videoSize.height) * 100}%`,
                  }}
                >
                  <span>
                    {detection.label} {Number(detection.confidence || 0).toFixed(2)}
                  </span>
                </div>
              );
            })}
        </div>
      </div>

      <div className="viewer-controls">
        <label className="toggle">
          <input
            type="checkbox"
            checked={showAll}
            onChange={(event) => setShowAll(event.target.checked)}
          />
          <span>Show all detections while playing</span>
        </label>
        <p className="overlay-hint">
          {showAll
            ? `Showing ${displayedDetections.length} boxes from the closest analyzed frame.`
            : "Showing the selected detection only."}
        </p>
      </div>
    </section>
  );
}

function ResultCard({ item, onOpen }) {
  const second = Number(item.second || 0).toFixed(2);
  const box = Array.isArray(item.box) ? item.box.join(", ") : "";

  return (
    <article className="result">
      {/* The backend produces annotation images dynamically, so standard img avoids Next host setup. */}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={item.image_url} alt={`Annotated frame at ${second}s`} />
      <div className="meta">
        <div className="result-head">
          <h2>{second}s</h2>
          <button className="link-button" type="button" onClick={onOpen}>
            Open moment
          </button>
        </div>
        <div className="facts">
          <span className="fact">rank {item.rank}</span>
          <span className="fact">score {Number(item.score || 0).toFixed(3)}</span>
          <span className="fact">{item.label}</span>
          <span className="fact">conf {Number(item.confidence || 0).toFixed(2)}</span>
        </div>
        <p className="caption">{item.caption || item.text || item.label}</p>
        <p className="box">box: {box}</p>
      </div>
    </article>
  );
}

export default function Home() {
  const [backendStatus, setBackendStatus] = useState("Checking backend...");
  const [data, setData] = useState(null);
  const [activeResult, setActiveResult] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/health")
      .then((response) => response.json())
      .then((health) => {
        if (!cancelled) setBackendStatus(health.ok ? "Backend ready" : "Backend unavailable");
      })
      .catch(() => {
        if (!cancelled) setBackendStatus("Backend is not reachable");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  async function handleSubmit(event) {
    event.preventDefault();
    const body = new FormData(event.currentTarget);
    const query = String(body.get("query") || "").trim();
    if (!body.get("video") || !query) return;

    setLoading(true);
    setData(null);
    setActiveResult(null);
    setBackendStatus("Processing video...");
    try {
      const response = await fetch("/api/retrieve", { method: "POST", body });
      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(payload?.detail || `Retrieval failed (${response.status})`);
      }
      setData(payload);
      const searchText =
        payload.query_language === "vi" && payload.search_query
          ? `${query} -> ${payload.search_query}`
          : query;
      setBackendStatus(`${payload.results.length} results for "${searchText}"`);
    } catch (error) {
      setBackendStatus(error instanceof Error ? error.message : "Retrieval failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="shell">
      <section className="tool-panel">
        <div className="title-row">
          <div>
            <h1>Upload Video Moment Retrieval</h1>
            <p>Find moments that match an object or person prompt.</p>
          </div>
          <span className="status">{backendStatus}</span>
        </div>

        <form className="retrieve-form" onSubmit={handleSubmit}>
          <label className="field">
            <span>Video</span>
            <input name="video" type="file" accept="video/*" required />
          </label>
          <label className="field query-field">
            <span>Prompt</span>
            <input
              name="query"
              type="search"
              placeholder="Example: motorbike, white car, bus at night"
              autoComplete="off"
              required
            />
          </label>
          <label className="field language-field">
            <span>Language</span>
            <select name="query_language" defaultValue="en">
              <option value="en">English</option>
              <option value="vi">Tieng Viet</option>
            </select>
          </label>
          <label className="field small-field">
            <span>Top K</span>
            <input name="top_k" type="number" min="1" max="50" defaultValue="10" />
          </label>
          <label className="field small-field">
            <span>Sample step</span>
            <input name="sample_step" type="number" min="0.1" step="0.1" defaultValue="1" />
          </label>
          <label className="field small-field">
            <span>Max frames</span>
            <input name="max_frames" type="number" min="1" max="300" defaultValue="30" />
          </label>
          <label className="field turbo-field">
            <span>Embedding compression</span>
            <span className="form-toggle">
              <input name="turboquant" type="checkbox" value="true" />
              <span>TurboQuant V3 2-bit</span>
            </span>
          </label>
          <button type="submit" disabled={loading}>
            {loading ? "Working..." : "Retrieve"}
          </button>
        </form>
      </section>

      {data && (
        <section className="video-preview">
          <video src={data.video_url} controls preload="metadata" />
          <div>
            <h2>Uploaded video</h2>
            <p>
              {data.processed_moments || 0} detected moments processed. Open a result to inspect
              boxes.
            </p>
            <p className="search-mode">
              {data.search?.engine === "hnswlib" ? "HNSW" : "Exact"} embedding search
              {data.search?.turboquant?.enabled
                ? " · TurboQuant V3 2-bit Lloyd-Max compression"
                : ""}
              {data.search?.reranker?.enabled ? " · exact full-precision rerank" : ""}.
            </p>
            {data.query_language === "vi" && data.search_query && (
              <p className="translated-query">Translated query: {data.search_query}</p>
            )}
          </div>
        </section>
      )}

      {data && activeResult && (
        <MomentViewer data={data} result={activeResult} onClose={() => setActiveResult(null)} />
      )}

      <section className="results">
        {data &&
          (data.results.length ? (
            data.results.map((item, index) => (
              <ResultCard key={`${item.second}-${item.detection_index}-${index}`} item={item} onOpen={() => setActiveResult(item)} />
            ))
          ) : (
            <p className="empty">No detected moments matched this video.</p>
          ))}
      </section>
    </main>
  );
}
