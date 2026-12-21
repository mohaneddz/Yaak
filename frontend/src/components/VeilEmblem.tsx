import React from "react";

interface VeilEmblemProps {
  size?: number;
}

/**
 * Veil geometric veiled-eye emblem (#17131F ink squircle, #C4ADE7 lilac eye & veil, #9276BC deep lilac layer).
 */
export const VeilEmblem: React.FC<VeilEmblemProps> = ({ size = 34 }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 256 256"
    xmlns="http://www.w3.org/2000/svg"
    aria-label="Veil emblem"
  >
    <rect x="4" y="4" width="248" height="248" rx="58" fill="#17131F" />
    <path
      d="M36 128 C78 65 178 65 220 128 C178 191 78 191 36 128Z"
      fill="none"
      stroke="#C4ADE7"
      strokeWidth="10"
    />
    <circle cx="112" cy="128" r="29" fill="#C4ADE7" />
    <circle cx="112" cy="128" r="11" fill="#17131F" />
    <path
      d="M142 82 C110 112 173 145 142 174 C179 168 205 150 220 128 C201 101 173 87 142 82Z"
      fill="#C4ADE7"
    />
    <path
      d="M158 86 C139 116 188 141 158 170 C184 161 207 146 220 128 C204 107 182 93 158 86Z"
      fill="#9276BC"
    />
  </svg>
);
