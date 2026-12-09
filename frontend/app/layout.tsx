import type { Metadata, Viewport } from "next";
import { Inter, Newsreader, IBM_Plex_Mono } from "next/font/google";
import "./globals.css";

/* UI text — Inter, optical sizing on */
const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

/* Display headlines — a journal serif, for clinical gravitas */
const newsreader = Newsreader({
  subsets: ["latin"],
  weight: ["400", "500"],
  style: ["normal", "italic"],
  variable: "--font-display",
  display: "swap",
  adjustFontFallback: false,
});

/* Measurements, codes, session IDs */
const plexMono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "BeanHealth CLR — eye alignment measurement and screening",
  description:
    "Clinical decision support for squint: torch screening and a nine-gaze photo exam " +
    "with deviation ± error, for clinician review.",
  manifest: "/manifest.json",
  applicationName: "BeanHealth",
  appleWebApp: { capable: true, title: "BeanHealth", statusBarStyle: "default" },
  icons: {
    icon: [{ url: "/icons/favicon-32.png", sizes: "32x32", type: "image/png" },
           { url: "/icons/icon-192.png", sizes: "192x192", type: "image/png" }],
    apple: [{ url: "/icons/apple-touch-icon.png", sizes: "180x180" }],
  },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  maximumScale: 1,   // prevent zoom-in on input focus (mobile UX)
  themeColor: "#ffffff",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="min-h-full">
      <body
        className={`${inter.variable} ${newsreader.variable} ${plexMono.variable}
                    font-sans antialiased min-h-full bg-white text-ink-900`}
      >
        {children}
      </body>
    </html>
  );
}
