import React from "react";

interface VeilEmblemProps {
  size?: number;
}

/**
 * Abstract veiled-eye emblem: delicate almond eye contour softly draped by
 * translucent lilac-ivory veil curves.
 */
export const VeilEmblem: React.FC<VeilEmblemProps> = ({ size = 34 }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 48 48"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    aria-label="Veil emblem"
  >
    <defs>
      <linearGradient id="veilRibbon" x1="6" y1="4" x2="42" y2="44" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stopColor="#F2ECE4" stopOpacity="0.9" />
        <stop offset="55%" stopColor="#B99EE2" stopOpacity="0.55" />
        <stop offset="100%" stopColor="#856BB0" stopOpacity="0.1" />
      </linearGradient>
      <radialGradient id="eyeIris" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stopColor="#F2ECE4" stopOpacity="0.95" />
        <stop offset="55%" stopColor="#B99EE2" stopOpacity="0.7" />
        <stop offset="100%" stopColor="#191521" stopOpacity="0.9" />
      </radialGradient>
    </defs>

    {/* Outer abstract eye contour */}
    <path
      d="M7 24C12.2 15.8 18.2 12.2 24 12.2C29.8 12.2 35.8 15.8 41 24C35.8 32.2 29.8 35.8 24 35.8C18.2 35.8 12.2 32.2 7 24Z"
      stroke="#B99EE2"
      strokeOpacity="0.55"
      strokeWidth="1.25"
    />

    {/* Iris & pupil */}
    <circle cx="24" cy="24" r="6.5" fill="url(#eyeIris)" />
    <circle cx="24" cy="24" r="2.6" fill="#0A080D" />
    <circle cx="22.3" cy="22.4" r="1" fill="#F2ECE4" fillOpacity="0.9" />

    {/* Draped translucent veil curves */}
    <path
      d="M5 14C14 9 29 10 43 20C36 27 25 36 12 42"
      stroke="url(#veilRibbon)"
      strokeWidth="1.6"
      strokeLinecap="round"
    />
    <path
      d="M11 8C20 13 30 16 42 15"
      stroke="#F2ECE4"
      strokeOpacity="0.32"
      strokeWidth="1"
      strokeLinecap="round"
    />
  </svg>
);
