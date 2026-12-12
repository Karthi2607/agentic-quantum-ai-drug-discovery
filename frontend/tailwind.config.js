/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        bg:      "#060d1a",
        surface: "#0d1829",
        panel:   "#121f35",
        border:  "#1e3050",
        cyan:    "#00d4ff",
        violet:  "#9b6dff",
        emerald: "#00e5a0",
        amber:   "#ffb300",
        rose:    "#ff4d6d",
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "Fira Code", "Courier New", "monospace"],
        display: ["Space Grotesk", "Inter", "system-ui", "sans-serif"],
      },
      letterSpacing: {
        widest2: "0.28em",
      },
    },
  },
  plugins: [],
};
