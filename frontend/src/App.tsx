import React from "react";
import { createTheme, CssBaseline, ThemeProvider } from "@mui/material";
import AudioAnalysisPage from "./pages/AudioAnalysisPage";

const theme = createTheme({
  palette: {
    mode: "light",
    primary: { main: "#4F46E5" },
  },
  shape: { borderRadius: 14 },
  typography: {
    fontFamily: ["Inter", "system-ui", "Segoe UI", "Roboto", "Arial", "sans-serif"].join(","),
  },
});

export default function App() {
  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <AudioAnalysisPage />
    </ThemeProvider>
  );
}