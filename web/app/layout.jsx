import "./globals.css";

export const metadata = {
  title: "House Price Estimator",
  description: "Estimate the sale price of a house in Ames, Iowa with a machine learning model.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
