import React from "react";

/** Custom geometric SVG line-art for empty Library state (strict Yaak lavender/ink palette). */
export const EmptyLibraryArt: React.FC<{ width?: number }> = ({ width = 148 }) => (
  <svg
    width={width}
    height={Math.round(width * 0.68)}
    viewBox="0 0 180 122"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    aria-hidden="true"
    style={{ display: "block", margin: "0 auto 12px" }}
  >
    <rect x="20" y="18" width="140" height="86" rx="14" fill="#14101C" stroke="#352E45" strokeWidth="1.5" />
    <rect x="30" y="28" width="120" height="66" rx="8" fill="#0E0B14" stroke="#252030" strokeWidth="1" />
    {/* Film sprocket holes */}
    {[38, 56, 74, 92, 110, 128, 140].map((x) => (
      <React.Fragment key={x}>
        <rect x={x - 3} y="21.5" width="6" height="3.5" rx="1.2" fill="#352E45" />
        <rect x={x - 3} y="97" width="6" height="3.5" rx="1.2" fill="#352E45" />
      </React.Fragment>
    ))}
    {/* Stylized veiled eye / aperture in center */}
    <path
      d="M52 61 C69 39 111 39 128 61 C111 83 69 83 52 61Z"
      stroke="#C4ADE7"
      strokeWidth="2.2"
      strokeOpacity="0.85"
      fill="rgba(196, 173, 231, 0.06)"
    />
    <circle cx="84" cy="61" r="10.5" fill="#C4ADE7" fillOpacity="0.9" />
    <circle cx="84" cy="61" r="4" fill="#14101C" />
    <path
      d="M96 44 C84 55 108 67 96 78 C110 76 121 69 128 61 C120 51 109 46 96 44Z"
      fill="#9276BC"
      fillOpacity="0.72"
    />
  </svg>
);

/** Custom geometric SVG line-art for empty Studio / Watch viewport state. */
export const EmptyCinemaArt: React.FC<{ width?: number }> = ({ width = 156 }) => (
  <svg
    width={width}
    height={Math.round(width * 0.64)}
    viewBox="0 0 188 120"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    aria-hidden="true"
    style={{ display: "block", margin: "0 auto 12px" }}
  >
    <rect x="14" y="14" width="160" height="76" rx="12" fill="#14101C" stroke="#352E45" strokeWidth="1.5" />
    {/* Subtle cinema corner brackets */}
    <path d="M26 32 V24 H34" stroke="#C4ADE7" strokeOpacity="0.55" strokeWidth="1.5" strokeLinecap="round" />
    <path d="M162 32 V24 H154" stroke="#C4ADE7" strokeOpacity="0.55" strokeWidth="1.5" strokeLinecap="round" />
    <path d="M26 72 V80 H34" stroke="#C4ADE7" strokeOpacity="0.55" strokeWidth="1.5" strokeLinecap="round" />
    <path d="M162 72 V80 H154" stroke="#C4ADE7" strokeOpacity="0.55" strokeWidth="1.5" strokeLinecap="round" />
    {/* Center play aperture */}
    <circle cx="94" cy="52" r="19" fill="rgba(196, 173, 231, 0.08)" stroke="#C4ADE7" strokeOpacity="0.65" strokeWidth="1.6" />
    <path d="M89 43.5 L104 52 L89 60.5 Z" fill="#C4ADE7" fillOpacity="0.9" />
    {/* Mini stylized timeline tracks underneath */}
    <rect x="24" y="100" width="140" height="4" rx="2" fill="#252030" />
    <rect x="44" y="100" width="34" height="4" rx="2" fill="#C4ADE7" fillOpacity="0.7" />
    <rect x="108" y="100" width="22" height="4" rx="2" fill="#9276BC" fillOpacity="0.8" />
    <circle cx="88" cy="102" r="4" fill="#DFD0F7" />
  </svg>
);
