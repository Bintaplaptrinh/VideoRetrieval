import "./globals.css";

export const metadata = {
  title: "Upload Video Retrieval",
  icons: {
    icon: "data:,",
  },
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
