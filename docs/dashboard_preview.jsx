import { useState, useEffect, useRef } from "react";

const STREAM = 80;

function seed(arr, val) {
  for (let i = 0; i < arr.length; i++) arr[i] = val + (Math.random() - 0.5) * 0.1;
}

export default function FusePulse() {
  const [sbp, setSbp] = useState(0);
  const [dbp, setDbp] = useState(0);
  const [hr, setHr] = useState(0);
  const [ptt, setPtt] = useState(0);
  const [pwv, setPwv] = useState(0);
  const [asi, setAsi] = useState(0);
  const [motion, setMotion] = useState(false);
  const [calibrated, setCalibrated] = useState(false);
  const [fingerOn, setFingerOn] = useState(false);
  const [calSBP, setCalSBP] = useState("");
  const [calDBP, setCalDBP] = useState("");
  const [calMsg, setCalMsg] = useState("");
  const [history, setHistory] = useState([]);
  const [page, setPage] = useState("main");

  const waveW = useRef(new Array(STREAM).fill(0));
  const waveF = useRef(new Array(STREAM).fill(0));
  const ppgRef = useRef(null);
  const bpRef = useRef(null);
  const bpHistRef = useRef([]);
  const tRef = useRef(0);
  const pttRef = useRef(280);
  const calRef = useRef(null);

  // Simulate live PPG + vitals
  useEffect(() => {
    seed(waveW.current, 0);  // FIX: only on mount, not every render
    seed(waveF.current, 0);
    setFingerOn(true);
    const interval = setInterval(() => {
      tRef.current += 0.1;
      const t = tRef.current;

      // Heartbeat simulation: 72 bpm → period ~0.83s
      const beat = (t % 0.83) / 0.83;
      const pulse = beat < 0.15
        ? Math.sin((beat / 0.15) * Math.PI) * 3.2
        : beat < 0.4 ? Math.sin(((beat - 0.15) / 0.25) * Math.PI) * 1.1
        : 0;

      // Wrist is slightly ahead
      const wristBeat = ((t - 0.03) % 0.83) / 0.83;
      const wPulse = wristBeat < 0.15
        ? Math.sin((wristBeat / 0.15) * Math.PI) * 3.2
        : wristBeat < 0.4 ? Math.sin(((wristBeat - 0.15) / 0.25) * Math.PI) * 1.1
        : 0;

      const noise = () => (Math.random() - 0.5) * 0.15;
      waveW.current.push(wPulse + noise()); waveW.current.shift();
      waveF.current.push(pulse + noise());  waveF.current.shift();

      // Update vitals every 2s
      if (Math.floor(t * 5) % 10 === 0) {
        const newPTT = pttRef.current + (Math.random() - 0.5) * 8;
        pttRef.current = Math.max(200, Math.min(350, newPTT));
        const ptt_s = pttRef.current / 1000;
        const newPWV = 0.20 / ptt_s;

        let newSBP, newDBP;
        if (calRef.current) {
          const delta = calRef.current.ptt - pttRef.current;
          newSBP = calRef.current.sbp + 0.7 * delta;
          newDBP = calRef.current.dbp + 0.4 * delta;
        } else {
          newSBP = 9.0 / ptt_s + 88;
          newDBP = 5.0 / ptt_s + 50;
        }

        const newHR = 72 + Math.round((Math.random() - 0.5) * 6);
        // FIX 1: simulate occasional motion burst
        if (Math.random() < 0.07) {
          setMotion(true);
          setTimeout(() => setMotion(false), 1200);
        }
        setSbp(Math.round(newSBP));
        setDbp(Math.round(newDBP));
        setHr(newHR);
        setPtt(Math.round(pttRef.current));
        setPwv(parseFloat(newPWV.toFixed(2)));
        setAsi(parseFloat(newPWV.toFixed(2)));

        const record = {
          t: new Date().toLocaleTimeString(),
          sbp: Math.round(newSBP),
          dbp: Math.round(newDBP),
          hr: newHR,
          ptt: Math.round(pttRef.current)
        };
        bpHistRef.current = [...bpHistRef.current.slice(-29), record];
        setHistory([...bpHistRef.current]);
      }

      drawPPG();
      drawBP();
    }, 50);
    return () => clearInterval(interval);
  }, []);

  function drawPPG() {
    const canvas = ppgRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0f1117";
    ctx.fillRect(0, 0, W, H);

    // Grid
    ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
    for (let gy = H * 0.33; gy < H; gy += H * 0.33) {
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
    }

    const drawWave = (data, color, label, labelY) => {
      const max = Math.max(...data), min = Math.min(...data);
      const range = max - min || 1;
      ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 2;
      data.forEach((v, i) => {
        const x = (i / (data.length - 1)) * W;
        const y = H - ((v - min) / range) * H * 0.8 - H * 0.05;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.fillStyle = color; ctx.font = "11px sans-serif";
      ctx.fillText(label, 6, labelY);
    };

    drawWave(waveW.current, "#60a5fa", "Wrist PPG", 14);
    drawWave(waveF.current, "#f87171", "Finger PPG", 26);
  }

  function drawBP() {
    const canvas = bpRef.current;
    if (!canvas || bpHistRef.current.length < 2) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0f1117"; ctx.fillRect(0, 0, W, H);

    const hist = bpHistRef.current;
    const sbpV = hist.map(r => r.sbp), dbpV = hist.map(r => r.dbp);
    const all = [...sbpV, ...dbpV];
    const lo = Math.min(...all) - 8, hi = Math.max(...all) + 8;
    const range = hi - lo || 1;

    [120, 80].forEach(ref => {
      ctx.strokeStyle = "#1e3a5f"; ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      const ry = H - ((ref - lo) / range) * H * 0.85 - H * 0.05;
      ctx.beginPath(); ctx.moveTo(0, ry); ctx.lineTo(W, ry); ctx.stroke();
    });
    ctx.setLineDash([]);

    const plot = (vals, color) => {
      ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 2;
      vals.forEach((v, i) => {
        const x = (i / (vals.length - 1)) * W;
        const y = H - ((v - lo) / range) * H * 0.85 - H * 0.05;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      vals.forEach((v, i) => {
        const x = (i / (vals.length - 1)) * W;
        const y = H - ((v - lo) / range) * H * 0.85 - H * 0.05;
        ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill();
      });
    };
    plot(sbpV, "#60a5fa");
    plot(dbpV, "#f87171");

    ctx.font = "10px sans-serif";
    ctx.fillStyle = "#60a5fa"; ctx.fillText("SBP", 6, 14);
    ctx.fillStyle = "#f87171"; ctx.fillText("DBP", 36, 14);
  }

  function doCalibrate() {
    const s = parseFloat(calSBP), d = parseFloat(calDBP);
    if (!s || !d || ptt === 0) { setCalMsg("Enter both values and ensure finger is placed."); return; }
    calRef.current = { sbp: s, dbp: d, ptt: ptt };
    setCalibrated(true);
    setCalMsg(`Calibrated at PTT ${ptt} ms | SBP ${s} / DBP ${d} mmHg`);
  }

  const bpCat = sbp >= 140 || dbp >= 90 ? { label: "Hypertension", color: "#ef4444", bg: "#450a0a" }
              : sbp >= 130 || dbp >= 80 ? { label: "Elevated",     color: "#fcd34d", bg: "#451a03" }
              : sbp > 0                  ? { label: "Normal",       color: "#86efac", bg: "#14532d" }
              : { label: "No reading", color: "#94a3b8", bg: "#1e293b" };

  const asiLabel = asi > 12 ? "High stiffness" : asi > 8 ? "Mild stiffness" : asi > 0 ? "Normal" : "--";

  const s = { 
    root: { background: "#0f1117", minHeight: "100vh", padding: "14px", fontFamily: "-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif", color: "#e2e8f0" },
    header: { display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 },
    h1: { fontSize: 20, fontWeight: 600, color: "#f8fafc", margin: 0 },
    sub: { fontSize: 12, color: "#64748b", marginTop: 2 },
    dot: { width: 8, height: 8, borderRadius: "50%", background: "#22c55e", marginRight: 6, display: "inline-block" },
    grid: { display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(130px,1fr))", gap: 10, marginBottom: 14 },
    card: { background: "#1e2130", border: "1px solid #2d3348", borderRadius: 12, padding: "12px 14px" },
    lbl: { fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: ".8px", marginBottom: 5 },
    val: { fontSize: 26, fontWeight: 700, lineHeight: 1 },
    unit: { fontSize: 11, color: "#64748b", marginTop: 3 },
    badge: (bg, color) => ({ padding: "3px 10px", borderRadius: 20, fontSize: 11, fontWeight: 500, background: bg, color, marginRight: 6, marginBottom: 6, display: "inline-block" }),
    canvasWrap: { background: "#1e2130", border: "1px solid #2d3348", borderRadius: 12, padding: 12, marginBottom: 12 },
    canvasLbl: { fontSize: 10, color: "#64748b", letterSpacing: ".5px", marginBottom: 6 },
    section: { background: "#1e2130", border: "1px solid #2d3348", borderRadius: 12, padding: 14, marginBottom: 12 },
    input: { width: "100%", background: "#0f1117", border: "1px solid #374151", borderRadius: 8, color: "#f1f5f9", padding: "8px 10px", fontSize: 15, outline: "none", boxSizing: "border-box" },
    btn: { background: "#2563eb", color: "#fff", border: "none", borderRadius: 8, padding: "8px 16px", fontSize: 13, cursor: "pointer", fontWeight: 500 },
    btnDanger: { background: "#dc2626", color: "#fff", border: "none", borderRadius: 8, padding: "8px 16px", fontSize: 13, cursor: "pointer", marginLeft: 8 },
    nav: { display: "flex", gap: 8, marginBottom: 14 },
    navBtn: (active) => ({ background: active ? "#1d4ed8" : "#1e2130", color: active ? "#fff" : "#94a3b8", border: "1px solid " + (active ? "#2563eb" : "#2d3348"), borderRadius: 8, padding: "6px 14px", fontSize: 12, cursor: "pointer" }),
    tbl: { width: "100%", borderCollapse: "collapse", fontSize: 12 },
    th: { textAlign: "left", padding: "5px 6px", color: "#64748b", fontSize: 10, borderBottom: "1px solid #2d3348" },
    td: { padding: "5px 6px", borderBottom: "1px solid #1e293b", color: "#e2e8f0" },
  };

  return (
    <div style={s.root}>
      <div style={s.header}>
        <div>
          <div style={s.h1}>FusePulse</div>
          <div style={s.sub}>Cuffless BP Monitor — PTT Method</div>
        </div>
        <div style={{ display: "flex", alignItems: "center" }}>
          <span style={s.dot}></span>
          <span style={{ fontSize: 12, color: "#22c55e" }}>Live (simulated)</span>
        </div>
      </div>

      {/* Nav */}
      <div style={s.nav}>
        {["main", "waveforms", "calibrate", "history"].map(p => (
          <button key={p} style={s.navBtn(page === p)} onClick={() => setPage(p)}>
            {p.charAt(0).toUpperCase() + p.slice(1)}
          </button>
        ))}
      </div>

      {/* Status badges */}
      <div style={{ marginBottom: 12 }}>
        <span style={s.badge(bpCat.bg, bpCat.color)}>{bpCat.label}</span>
        <span style={s.badge(calibrated ? "#14532d" : "#451a03", calibrated ? "#86efac" : "#fcd34d")}>
          {calibrated ? "Calibrated" : "Pre-cal estimate"}
        </span>
        <span style={s.badge(fingerOn ? "#14532d" : "#450a0a", fingerOn ? "#86efac" : "#fca5a5")}>
          {fingerOn ? "Finger detected" : "No finger"}
        </span>
        <span style={s.badge(motion ? "#451a03" : "#1e293b", motion ? "#fcd34d" : "#94a3b8")}>
          {motion ? "Motion!" : "Stable"}
        </span>
      </div>

      {page === "main" && (
        <>
          <div style={s.grid}>
            <div style={{ ...s.card, gridColumn: "span 2", background: "linear-gradient(135deg,#1e2d40,#1e2130)", borderColor: "#2d4a6e" }}>
              <div style={s.lbl}>Blood Pressure</div>
              <div style={{ ...s.val, fontSize: 34, color: "#60a5fa" }}>
                {sbp > 0 ? `${sbp} / ${dbp}` : "-- / --"}
              </div>
              <div style={s.unit}>mmHg  systolic / diastolic</div>
            </div>
            <div style={s.card}>
              <div style={s.lbl}>Heart Rate</div>
              <div style={{ ...s.val, color: "#f87171" }}>{hr || "--"}</div>
              <div style={s.unit}>bpm</div>
            </div>
            <div style={s.card}>
              <div style={s.lbl}>PTT</div>
              <div style={{ ...s.val, color: "#a78bfa" }}>{ptt || "--"}</div>
              <div style={s.unit}>milliseconds</div>
            </div>
            <div style={s.card}>
              <div style={s.lbl}>PWV</div>
              <div style={{ ...s.val, color: "#34d399" }}>{pwv || "--"}</div>
              <div style={s.unit}>m/s</div>
            </div>
            <div style={s.card}>
              <div style={s.lbl}>ASI</div>
              <div style={{ ...s.val, color: "#34d399" }}>{asi || "--"}</div>
              <div style={s.unit}>{asiLabel}</div>
            </div>
          </div>
          <div style={s.canvasWrap}>
            <div style={s.canvasLbl}>LIVE PPG WAVEFORMS</div>
            <canvas ref={ppgRef} width={680} height={110} style={{ width: "100%", display: "block" }} />
          </div>
          <div style={s.canvasWrap}>
            <div style={s.canvasLbl}>BP TREND</div>
            <canvas ref={bpRef} width={680} height={80} style={{ width: "100%", display: "block" }} />
          </div>
        </>
      )}

      {page === "waveforms" && (
        <>
          <div style={s.canvasWrap}>
            <div style={s.canvasLbl}>LIVE PPG — WRIST (BLUE) & FINGER (RED)</div>
            <canvas ref={ppgRef} width={680} height={160} style={{ width: "100%", display: "block" }} />
          </div>
          <div style={s.section}>
            <div style={{ fontSize: 13, fontWeight: 500, color: "#f1f5f9", marginBottom: 10 }}>PTT Measurement</div>
            <p style={{ fontSize: 12, color: "#94a3b8", lineHeight: 1.7 }}>
              The wrist pulse (blue) arrives slightly <b style={{ color: "#60a5fa" }}>earlier</b> than the finger pulse (red) because the heart is closer to the wrist.
              The time difference between the two peaks is the <b style={{ color: "#a78bfa" }}>Pulse Transit Time (PTT = {ptt} ms)</b>.
              A shorter PTT means stiffer arteries and higher blood pressure.
            </p>
          </div>
        </>
      )}

      {page === "calibrate" && (
        <div style={s.section}>
          <div style={{ fontSize: 14, fontWeight: 500, color: "#f1f5f9", marginBottom: 4 }}>One-Shot Calibration</div>
          <p style={{ fontSize: 12, color: "#64748b", marginBottom: 14, lineHeight: 1.6 }}>
            Take a traditional cuff reading right now, enter the values, then click Calibrate.
            The device personalises its PTT-BP formula to your arterial characteristics.
          </p>
          <div style={{ display: "flex", gap: 10, marginBottom: 12 }}>
            <div style={{ flex: 1 }}>
              <div style={{ fontSize: 11, color: "#94a3b8", marginBottom: 4 }}>Systolic (SBP)</div>
              <input style={s.input} type="number" placeholder="e.g. 120" value={calSBP} onChange={e => setCalSBP(e.target.value)} />
            </div>
            <div style={{ flex: 1 }}>
              <div style={{ fontSize: 11, color: "#94a3b8", marginBottom: 4 }}>Diastolic (DBP)</div>
              <input style={s.input} type="number" placeholder="e.g. 80" value={calDBP} onChange={e => setCalDBP(e.target.value)} />
            </div>
          </div>
          <button style={s.btn} onClick={doCalibrate}>Calibrate now</button>
          <button style={s.btnDanger} onClick={() => { setCalibrated(false); calRef.current = null; setCalMsg("Reset. Place finger and recalibrate."); }}>Reset</button>
          {calMsg && <div style={{ fontSize: 12, color: "#86efac", marginTop: 10 }}>{calMsg}</div>}
          <div style={{ marginTop: 18, padding: "12px", background: "#0f1117", borderRadius: 8 }}>
            <div style={{ fontSize: 11, color: "#64748b", marginBottom: 6 }}>Current PTT captured</div>
            <div style={{ fontSize: 20, color: "#a78bfa", fontWeight: 600 }}>{ptt || "--"} ms</div>
          </div>
        </div>
      )}

      {page === "history" && (
        <div style={s.section}>
          <div style={{ fontSize: 14, fontWeight: 500, color: "#f1f5f9", marginBottom: 12 }}>Reading History</div>
          <table style={s.tbl}>
            <thead>
              <tr>
                {["#","Time","SBP","DBP","HR","PTT","Status"].map(h => <th key={h} style={s.th}>{h}</th>)}
              </tr>
            </thead>
            <tbody>
              {history.length === 0 ? (
                <tr><td colSpan={7} style={{ ...s.td, textAlign: "center", color: "#64748b" }}>No readings yet</td></tr>
              ) : [...history].reverse().map((r, i) => {
                const cat = r.sbp >= 140 ? { l: "High", c: "#f87171" }
                          : r.sbp >= 130 ? { l: "Elevated", c: "#fcd34d" }
                          : { l: "Normal", c: "#86efac" };
                return (
                  <tr key={i}>
                    <td style={s.td}>{history.length - i}</td>
                    <td style={s.td}>{r.t}</td>
                    <td style={{ ...s.td, color: "#60a5fa", fontWeight: 500 }}>{r.sbp}</td>
                    <td style={{ ...s.td, color: "#f87171" }}>{r.dbp}</td>
                    <td style={s.td}>{r.hr}</td>
                    <td style={{ ...s.td, color: "#a78bfa" }}>{r.ptt} ms</td>
                    <td style={{ ...s.td, color: cat.c }}>{cat.l}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <div style={{ textAlign: "center", fontSize: 11, color: "#334155", marginTop: 12 }}>
        FusePulse v1.1 — Academic prototype. Not a medical device.
      </div>
    </div>
  );
}
