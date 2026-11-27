/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        paper: {
          DEFAULT: "#FAF9F5",
          subtle: "#F3F1EA",
          card: "#FFFFFF",
          rule: "#E4E0D6",
        },
        ink: {
          DEFAULT: "#181A1F",
          secondary: "#4B505C",
          muted: "#6F7480",
        },
        indigoChem: {
          DEFAULT: "#1E40AF",
          soft: "#EEF2FF",
          hover: "#1D3691",
        },
        vermilion: {
          DEFAULT: "#C2410C",
          soft: "#FFF7ED",
        },
      },
      fontFamily: {
        serif: [
          '"Noto Serif SC"',
          '"Source Han Serif SC"',
          '"Songti SC"',
          'Georgia',
          'serif',
        ],
        sans: [
          '"Noto Sans SC"',
          '"PingFang SC"',
          '"Microsoft YaHei"',
          'Inter',
          'system-ui',
          'sans-serif',
        ],
        mono: [
          '"JetBrains Mono"',
          'ui-monospace',
          'SFMono-Regular',
          'Menlo',
          'monospace',
        ],
      },
      boxShadow: {
        editorial: "0 1px 2px rgba(24, 26, 31, 0.04), 0 8px 24px -12px rgba(24, 26, 31, 0.08)",
        stage: "0 1px 3px rgba(24, 26, 31, 0.05), 0 12px 32px -16px rgba(24, 26, 31, 0.1)",
      },
    },
  },
  plugins: [],
};
