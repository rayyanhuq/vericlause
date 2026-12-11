/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Public Sans"', 'system-ui', 'sans-serif'],
        serif: ['"Source Serif 4"', 'Georgia', 'serif'],
      },
      colors: {
        ink: '#1C2733',
        inksoft: '#5B6877',
        mist: '#EDF0F3',
        rule: '#D5DBE2',
        brand: '#0E5A6B',
        branddark: '#0A4452',
        desk: '#2A3441',
      },
    },
  },
  plugins: [],
};
