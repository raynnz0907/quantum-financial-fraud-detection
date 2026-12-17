/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        finintel: {
          teal: "#0A4F55",
          "teal-dark": "#07393E",
          "teal-soft": "#88AEB3",
          mist: "#F2F7F8",
          "mist-deep": "#E7F0F2",
          ink: "#0F292E",
        },
      },
      fontFamily: {
        sans: [
          "Inter",
          "Plus Jakarta Sans",
          "Segoe UI",
          "system-ui",
          "-apple-system",
          "sans-serif",
        ],
      },
    },
  },
  plugins: [],
};
