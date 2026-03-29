import { useMemo, useRef, useState, useEffect } from "react";
import {
  AppBar,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  Divider,
  Drawer,
  Grid,
  LinearProgress,
  List,
  ListItem,
  ListItemButton,
  ListItemIcon,
  ListItemText,
  Stack,
  Toolbar,
  Typography,
  alpha,
} from "@mui/material";
import CloudUploadOutlinedIcon from "@mui/icons-material/CloudUploadOutlined";
import GraphicEqOutlinedIcon from "@mui/icons-material/GraphicEqOutlined";
import RecordVoiceOverOutlinedIcon from "@mui/icons-material/RecordVoiceOverOutlined";
import GroupsOutlinedIcon from "@mui/icons-material/GroupsOutlined";
import InsightsOutlinedIcon from "@mui/icons-material/InsightsOutlined";
import DownloadOutlinedIcon from "@mui/icons-material/DownloadOutlined";
import DescriptionOutlinedIcon from "@mui/icons-material/DescriptionOutlined";
import {
  ResponsiveContainer,
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API_BASE = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

type TranscriptLine = {
  start: number;
  end: number;
  speaker: string;
  text: string;
};

type AnalyzeResponse = {
  filename: string;
  durationSec: number;
  sampleRate: number;
  transcript: TranscriptLine[];
  speakerCounts: Record<string, number>;
  speakerTimeSec: Record<string, number>;
  modelResult: { label: string; confidence: number };
  quality: { noiseLevel: number; silencePct: number; clippingRisk: "Low" | "Medium" | "High" };
  series: {
    rms: { t: number; v: number }[];
    silence: { t: number; v: number }[];
  };
};

const speakerColor: Record<string, string> = {
  S1: "#4338CA",
  S2: "#0284C7",
};

function formatTime(sec: number) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function StatCard(props: { label: string; value: string; hint?: string }) {
  return (
    <Card sx={{ borderRadius: 3, height: "100%" }}>
      <CardContent>
        <Typography variant="caption" color="text.secondary">
          {props.label}
        </Typography>
        <Typography variant="h6" fontWeight={800} sx={{ mt: 0.5 }}>
          {props.value}
        </Typography>
        {props.hint ? (
          <Typography variant="caption" color="text.secondary">
            {props.hint}
          </Typography>
        ) : null}
      </CardContent>
    </Card>
  );
}

function downloadTextFile(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function transcriptToTxt(data: AnalyzeResponse): string {
  return data.transcript
    .map((line) => `[${formatTime(line.start)}–${formatTime(line.end)}] ${line.speaker}: ${line.text}`)
    .join("\n\n");
}

function transcriptToSrt(data: AnalyzeResponse): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  const ts = (sec: number) => {
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = Math.floor(sec % 60);
    const ms = Math.floor((sec % 1) * 1000);
    return `${pad(h)}:${pad(m)}:${pad(s)},${String(ms).padStart(3, "0")}`;
  };
  return data.transcript
    .map((line, i) => `${i + 1}\n${ts(line.start)} --> ${ts(line.end)}\n${line.speaker}: ${line.text}`)
    .join("\n\n");
}

export default function AudioAnalysisPage() {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);

  const drawerWidth = 270;
  const hasUploaded = Boolean(file);
  const hasResult = Boolean(analysis);

  const [activeSectionId, setActiveSectionId] = useState<string>("overview");

  useEffect(() => {
    if (!hasUploaded) {
      setActiveSectionId("overview");
    }
  }, [hasUploaded]);

  useEffect(() => {
    if (!file) {
      setAnalysis(null);
      setAnalyzeError(null);
      setAnalyzing(false);
      return;
    }

    const ac = new AbortController();
    setAnalyzing(true);
    setAnalyzeError(null);
    setAnalysis(null);

    (async () => {
      try {
        const form = new FormData();
        form.append("file", file, file.name);
        const res = await fetch(`${API_BASE}/api/analyze`, {
          method: "POST",
          headers: { accept: "application/json" },
          body: form,
          signal: ac.signal,
        });
        if (!res.ok) {
          const t = await res.text();
          throw new Error(t || `HTTP ${res.status}`);
        }
        const data = (await res.json()) as AnalyzeResponse;
        setAnalysis(data);
      } catch (e) {
        if (e instanceof DOMException && e.name === "AbortError") return;
        setAnalyzeError(e instanceof Error ? e.message : "Analysis failed");
      } finally {
        setAnalyzing((v) => (ac.signal.aborted ? v : false));
      }
    })();

    return () => ac.abort();
  }, [file]);

  const sections = [
    { id: "overview", label: "Overview", icon: <InsightsOutlinedIcon /> },
    { id: "signals", label: "Signals", icon: <GraphicEqOutlinedIcon /> },
    { id: "transcript", label: "Transcript", icon: <RecordVoiceOverOutlinedIcon /> },
    { id: "speakers", label: "Speakers", icon: <GroupsOutlinedIcon /> },
    { id: "exports", label: "Exports", icon: <DownloadOutlinedIcon /> },
  ] as const;

  const activeSectionLabel =
    sections.find((s) => s.id === activeSectionId)?.label ?? "Overview";

  const timelineData = useMemo(() => {
    if (!analysis) return [];
    const silenceByT = new Map(analysis.series.silence.map((p) => [p.t, p.v]));
    return analysis.series.rms.map((p) => ({
      t: p.t,
      rms: Number(p.v.toFixed(3)),
      silence: silenceByT.get(p.t) ?? 0,
    }));
  }, [analysis]);

  const speakerCountData = useMemo(
    () =>
      analysis
        ? Object.entries(analysis.speakerCounts).map(([speaker, count]) => ({
            speaker,
            count,
            fill: speakerColor[speaker] ?? "#64748B",
          }))
        : [],
    [analysis]
  );

  const speakerTimeData = useMemo(
    () =>
      analysis
        ? Object.entries(analysis.speakerTimeSec).map(([speaker, sec]) => ({
            speaker,
            sec: Number(sec.toFixed(1)),
            fill: speakerColor[speaker] ?? "#64748B",
          }))
        : [],
    [analysis]
  );

  const confidencePct = analysis ? Math.round(analysis.modelResult.confidence * 100) : 0;

  function scrollToSection(id: string) {
    const el = document.getElementById(id);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function onPickFile(nextFile: File | null) {
    setFile(nextFile);
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setAudioUrl(nextFile ? URL.createObjectURL(nextFile) : null);
  }

  function seekTo(sec: number) {
    if (!audioRef.current) return;
    audioRef.current.currentTime = sec;
    void audioRef.current.play();
  }

  return (
    <Box
      sx={{
        minHeight: "100vh",
        display: "flex",
        bgcolor: (t) => alpha(t.palette.primary.main, 0.03),
      }}
    >
      <Drawer
        variant="persistent"
        open
        sx={{
          width: drawerWidth,
          flexShrink: 0,
          "& .MuiDrawer-paper": {
            width: drawerWidth,
            boxSizing: "border-box",
            borderRightColor: "divider",
            height: "100%",
            minHeight: "100vh",
          },
        }}
      >
        <Box sx={{ p: 2 }}>
          <Stack direction="row" spacing={1.5} alignItems="center" sx={{ mb: 2 }}>
            <Box
              sx={{
                width: 40,
                height: 40,
                borderRadius: 2,
                display: "grid",
                placeItems: "center",
                fontWeight: 800,
                color: "primary.main",
                bgcolor: (t) => alpha(t.palette.primary.main, 0.12),
              }}
            >
              A
            </Box>
            <Box sx={{ minWidth: 0 }}>
              <Typography variant="subtitle1" fontWeight={800} lineHeight={1.2}>
                Audio Analyzer
              </Typography>
            </Box>
          </Stack>
        </Box>

        <List sx={{ px: 1 }}>
          {sections.map((section) => {
            const isActive = hasResult && activeSectionId === section.id;
            return (
              <ListItem disablePadding key={section.id} sx={{ mb: 0.5 }}>
                <ListItemButton
                  disabled={!hasResult}
                  selected={isActive}
                  onClick={() => {
                    setActiveSectionId(section.id);
                    scrollToSection(section.id);
                  }}
                  sx={{
                    borderRadius: 2,
                    py: 1.1,
                    px: 1.25,
                    position: "relative",
                    overflow: "hidden",
                    transition: "background-color 0.2s ease, box-shadow 0.2s ease, color 0.2s ease",
                    color: "text.primary",
                    "&:hover": {
                      bgcolor: (t) => alpha(t.palette.primary.main, hasResult ? 0.06 : 0),
                    },
                    "&.Mui-disabled": {
                      opacity: 0.5,
                    },
                    "& .MuiListItemIcon-root": {
                      color: isActive ? "primary.main" : "text.secondary",
                      transition: "color 0.2s ease",
                    },
                    "&.Mui-selected": {
                      bgcolor: (t) =>
                        t.palette.mode === "dark"
                          ? alpha(t.palette.primary.main, 0.16)
                          : alpha(t.palette.primary.main, 0.09),
                      color: "primary.main",
                      boxShadow: (t) =>
                        `0 1px 2px ${alpha(t.palette.common.black, t.palette.mode === "dark" ? 0.25 : 0.06)}, 0 6px 20px ${alpha(t.palette.primary.main, t.palette.mode === "dark" ? 0.28 : 0.2)}`,
                      "&::before": {
                        content: '""',
                        position: "absolute",
                        left: 0,
                        top: 10,
                        bottom: 10,
                        width: 3,
                        borderRadius: "0 4px 4px 0",
                        bgcolor: "primary.main",
                      },
                      "&:hover": {
                        bgcolor: (t) =>
                          t.palette.mode === "dark"
                            ? alpha(t.palette.primary.main, 0.2)
                            : alpha(t.palette.primary.main, 0.12),
                      },
                      "& .MuiListItemIcon-root": {
                        color: "primary.main",
                      },
                    },
                  }}
                >
                  <ListItemIcon sx={{ minWidth: 40 }}>{section.icon}</ListItemIcon>
                  <ListItemText
                    primary={section.label}
                    primaryTypographyProps={{
                      fontWeight: isActive ? 700 : 600,
                      variant: "body2",
                      sx: {
                        color: isActive ? "primary.main" : "text.primary",
                        letterSpacing: 0.01,
                      },
                    }}
                  />
                </ListItemButton>
              </ListItem>
            );
          })}
        </List>
      </Drawer>

      <Box sx={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column" }}>
        <AppBar
          position="sticky"
          elevation={0}
          color="transparent"
          sx={{
            top: 0,
            borderBottom: 1,
            borderColor: "divider",
            bgcolor: (t) => alpha(t.palette.background.paper, 0.88),
            backdropFilter: "blur(10px)",
          }}
        >
          <Toolbar
            disableGutters
            sx={{
              minHeight: 56,
              px: 2,
              gap: 2,
              width: "100%",
              boxSizing: "border-box",
              display: "flex",
              alignItems: "center",
            }}
          >
            <Stack direction="row" spacing={1.5} alignItems="center" sx={{ flex: 1, minWidth: 0 }}>
              <Box sx={{ minWidth: 0 }}>
                <Typography variant="subtitle1" fontWeight={800} noWrap>
                  {hasUploaded ? activeSectionLabel : "Audio analysis"}
                </Typography>
                <Typography variant="caption" color="text.secondary" noWrap display="block">
                  {hasUploaded
                    ? analyzing
                      ? "Analyzing…"
                      : analyzeError
                        ? analyzeError
                        : analysis?.filename ?? file?.name ?? ""
                    : "Upload a file to view insights and exports"}
                </Typography>
              </Box>
              {hasUploaded && analysis ? (
                <Chip
                  size="small"
                  label={formatTime(analysis.durationSec)}
                  variant="outlined"
                  sx={{ flexShrink: 0, display: { xs: "none", sm: "flex" } }}
                />
              ) : null}
            </Stack>
            <Button
              variant="contained"
              component="label"
              startIcon={<CloudUploadOutlinedIcon />}
              size="small"
              sx={{ flexShrink: 0 }}
            >
              {hasUploaded ? "Upload new" : "Upload audio"}
              <input
                hidden
                type="file"
                accept="audio/*"
                onChange={(e) => onPickFile(e.target.files?.[0] ?? null)}
              />
            </Button>
          </Toolbar>
        </AppBar>

        <Box component="main" sx={{ flex: 1, minWidth: 0, px: { xs: 2, md: 3 }, py: 3 }}>
          <Stack spacing={3}>
            {!hasUploaded ? (
              <Box
                id="upload"
                sx={{
                  minHeight: "calc(100vh - 140px)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                <Card
                  sx={{
                    borderRadius: 3,
                    width: "100%",
                    flex: 1,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    minHeight: { xs: 320, md: 420 },
                  }}
                >
                  <CardContent sx={{ p: { xs: 4, md: 6 }, width: "100%", maxWidth: 720 }}>
                    <Stack spacing={2} alignItems="center" textAlign="center">
                      <Typography variant="h5" fontWeight={900}>
                        Upload
                      </Typography>
                      <Typography variant="body2" color="text.secondary">
                        Upload audio to run analysis on your API ({API_BASE}).
                      </Typography>
                      <Button variant="contained" component="label" startIcon={<CloudUploadOutlinedIcon />} size="large">
                        Upload audio
                        <input
                          hidden
                          type="file"
                          accept="audio/*"
                          onChange={(e) => onPickFile(e.target.files?.[0] ?? null)}
                        />
                      </Button>
                    </Stack>
                  </CardContent>
                </Card>
              </Box>
            ) : analyzing ? (
              <Card sx={{ borderRadius: 3, py: 6 }}>
                <CardContent>
                  <Stack spacing={2} alignItems="center">
                    <Typography variant="subtitle1" fontWeight={700}>
                      Analyzing {file?.name}…
                    </Typography>
                    <LinearProgress sx={{ width: "100%", maxWidth: 400 }} />
                  </Stack>
                </CardContent>
              </Card>
            ) : analyzeError ? (
              <Card sx={{ borderRadius: 3 }}>
                <CardContent>
                  <Stack spacing={2}>
                    <Typography color="error" variant="body2">
                      {analyzeError}
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      Check that the API is running and CORS allows this origin, or set VITE_API_URL.
                    </Typography>
                    <Button variant="outlined" onClick={() => file && setFile(null)}>
                      Clear and try another file
                    </Button>
                  </Stack>
                </CardContent>
              </Card>
            ) : analysis ? (
              <>
                <Box id="overview">
                  <Typography variant="h5" fontWeight={900}>
                    Overview
                  </Typography>
                  <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
                    High-level summary of the analyzed audio.
                  </Typography>

                  <Grid container spacing={1.5}>
                    <Grid item xs={12} sm={6} md={3}>
                      <StatCard label="File Name" value={analysis.filename} hint="Input audio" />
                    </Grid>
                    <Grid item xs={6} sm={3} md={3}>
                      <StatCard label="Duration" value={`${analysis.durationSec}s`} />
                    </Grid>
                    <Grid item xs={6} sm={3} md={3}>
                      <StatCard label="Sample Rate" value={`${analysis.sampleRate} Hz`} />
                    </Grid>
                    <Grid item xs={12} sm={6} md={3}>
                      <StatCard
                        label="Model Label"
                        value={analysis.modelResult.label}
                        hint={`${confidencePct}% confidence`}
                      />
                    </Grid>
                  </Grid>

                  <Card sx={{ borderRadius: 3, mt: 1.5 }}>
                    <CardContent>
                      <Typography variant="subtitle2" fontWeight={800} sx={{ mb: 1 }}>
                        Audio preview
                      </Typography>
                      <audio ref={audioRef} controls src={audioUrl ?? undefined} style={{ width: "100%" }} />
                    </CardContent>
                  </Card>

                  <Card sx={{ borderRadius: 3, mt: 1.5 }}>
                    <CardContent>
                      <Typography variant="subtitle2" fontWeight={800} sx={{ mb: 1 }}>
                        Model confidence
                      </Typography>
                      <LinearProgress variant="determinate" value={Math.min(100, confidencePct)} />
                      <Typography variant="caption" color="text.secondary">
                        Confidence score: {confidencePct}%
                      </Typography>
                    </CardContent>
                  </Card>
                </Box>

                <Divider />

                <Box id="signals">
                  <Typography variant="h5" fontWeight={900}>
                    Signals
                  </Typography>
                  <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
                    RMS energy and silence markers over the full timeline.
                  </Typography>

                  <Grid container spacing={1.5}>
                    <Grid item xs={12} md={8}>
                      <Card sx={{ borderRadius: 3, height: "100%" }}>
                        <CardContent>
                          <Typography variant="subtitle2" fontWeight={800} sx={{ mb: 1 }}>
                            Signal timeline
                          </Typography>
                          <Box sx={{ width: "100%", height: 290 }}>
                            <ResponsiveContainer>
                              <AreaChart data={timelineData}>
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis dataKey="t" tickFormatter={(t) => `${t}s`} />
                                <YAxis />
                                <Tooltip labelFormatter={(v) => `t = ${v}s`} />
                                <Legend />
                                <Area type="monotone" dataKey="rms" stroke="#22C55E" fill={alpha("#22C55E", 0.25)} name="RMS" />
                                <Area type="stepAfter" dataKey="silence" stroke="#F97316" fill={alpha("#F97316", 0.2)} name="Silence" />
                              </AreaChart>
                            </ResponsiveContainer>
                          </Box>
                        </CardContent>
                      </Card>
                    </Grid>

                    <Grid item xs={12} md={4}>
                      <Stack spacing={1.5}>
                        <StatCard label="Noise Level" value={analysis.quality.noiseLevel.toFixed(2)} hint="0 (clean) to 1 (noisy)" />
                        <StatCard label="Silence Ratio" value={`${analysis.quality.silencePct}%`} />
                        <StatCard label="Clipping Risk" value={analysis.quality.clippingRisk} />
                      </Stack>
                    </Grid>
                  </Grid>
                </Box>

                <Divider />

                <Box id="transcript">
                  <Typography variant="h5" fontWeight={900}>
                    Transcript
                  </Typography>
                  <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
                    Speaker-separated transcript with clickable timestamps.
                  </Typography>

                  <Card sx={{ borderRadius: 3 }}>
                    <CardContent>
                      <List disablePadding>
                        {analysis.transcript.map((line, idx) => {
                          const c = speakerColor[line.speaker] ?? "#64748B";
                          return (
                            <ListItem
                              key={`${line.start}-${idx}`}
                              disableGutters
                              sx={{
                                px: 1,
                                py: 0.9,
                                borderRadius: 2,
                                cursor: "pointer",
                                "&:hover": { bgcolor: (t) => alpha(t.palette.primary.main, 0.06) },
                              }}
                              onClick={() => seekTo(line.start)}
                            >
                              <Stack direction="row" spacing={1.25} sx={{ width: "100%" }}>
                                <Chip
                                  size="small"
                                  label={line.speaker}
                                  sx={{
                                    minWidth: 44,
                                    bgcolor: alpha(c, 0.16),
                                    color: c,
                                    fontWeight: 800,
                                  }}
                                />
                                <Box sx={{ flex: 1 }}>
                                  <Typography variant="caption" color="text.secondary">
                                    {formatTime(line.start)} - {formatTime(line.end)}
                                  </Typography>
                                  <Typography variant="body2">{line.text}</Typography>
                                </Box>
                              </Stack>
                            </ListItem>
                          );
                        })}
                      </List>
                    </CardContent>
                  </Card>
                </Box>

                <Divider />

                <Box id="speakers">
                  <Typography variant="h5" fontWeight={900}>
                    Speakers
                  </Typography>
                  <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
                    Utterance counts and total speaking time by speaker.
                  </Typography>

                  <Grid container spacing={1.5}>
                    <Grid item xs={12} md={6}>
                      <Card sx={{ borderRadius: 3 }}>
                        <CardContent>
                          <Typography variant="subtitle2" fontWeight={800} sx={{ mb: 1 }}>
                            Utterances per speaker
                          </Typography>
                          <Box sx={{ width: "100%", height: 260 }}>
                            <ResponsiveContainer>
                              <BarChart data={speakerCountData}>
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis dataKey="speaker" />
                                <YAxis allowDecimals={false} />
                                <Tooltip />
                                <Bar dataKey="count" />
                              </BarChart>
                            </ResponsiveContainer>
                          </Box>
                        </CardContent>
                      </Card>
                    </Grid>

                    <Grid item xs={12} md={6}>
                      <Card sx={{ borderRadius: 3 }}>
                        <CardContent>
                          <Typography variant="subtitle2" fontWeight={800} sx={{ mb: 1 }}>
                            Talk time (seconds)
                          </Typography>
                          <Box sx={{ width: "100%", height: 260 }}>
                            <ResponsiveContainer>
                              <BarChart data={speakerTimeData}>
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis dataKey="speaker" />
                                <YAxis />
                                <Tooltip />
                                <Bar dataKey="sec" />
                              </BarChart>
                            </ResponsiveContainer>
                          </Box>
                        </CardContent>
                      </Card>
                    </Grid>
                  </Grid>
                </Box>

                <Divider />

                <Box id="exports">
                  <Typography variant="h5" fontWeight={900}>
                    Exports
                  </Typography>
                  <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
                    Download analysis results from the current response.
                  </Typography>

                  <Card sx={{ borderRadius: 3 }}>
                    <CardContent>
                      <Grid container spacing={1.5}>
                        <Grid item xs={12} md={4}>
                          <Button
                            fullWidth
                            variant="outlined"
                            startIcon={<DescriptionOutlinedIcon />}
                            onClick={() =>
                              downloadTextFile(
                                `${analysis.filename.replace(/\.[^.]+$/, "")}_analysis.json`,
                                JSON.stringify(analysis, null, 2),
                                "application/json"
                              )
                            }
                          >
                            Download JSON
                          </Button>
                        </Grid>
                        <Grid item xs={12} md={4}>
                          <Button
                            fullWidth
                            variant="outlined"
                            startIcon={<DescriptionOutlinedIcon />}
                            onClick={() =>
                              downloadTextFile(
                                `${analysis.filename.replace(/\.[^.]+$/, "")}_transcript.txt`,
                                transcriptToTxt(analysis),
                                "text/plain"
                              )
                            }
                          >
                            Download TXT Transcript
                          </Button>
                        </Grid>
                        <Grid item xs={12} md={4}>
                          <Button
                            fullWidth
                            variant="outlined"
                            startIcon={<DownloadOutlinedIcon />}
                            onClick={() =>
                              downloadTextFile(
                                `${analysis.filename.replace(/\.[^.]+$/, "")}_transcript.srt`,
                                transcriptToSrt(analysis),
                                "text/plain"
                              )
                            }
                          >
                            Download SRT
                          </Button>
                        </Grid>
                      </Grid>
                    </CardContent>
                  </Card>
                </Box>

                <Typography variant="caption" color="text.secondary" sx={{ textAlign: "center" }}>
                  React + MUI + Recharts • Live analysis from API
                </Typography>
              </>
            ) : null}
          </Stack>
        </Box>
      </Box>
    </Box>
  );
}