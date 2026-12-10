/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./templates/**/*.html",
    "./static/**/*.js"
  ],
  theme: {
    extend: {
      colors: {
        navy: {
          800: "#1e293b",
          900: "#0f172a",
          950: "#090d16"
        },
        brandTeal: {
          500: "#14b8a6",
          600: "#0d9488",
          700: "#0f766e"
        }
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto", "sans-serif"]
      }
    }
  },
  plugins: []
};
