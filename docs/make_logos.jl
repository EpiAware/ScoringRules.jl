# Writes the package logos into docs/src/assets from one drawing of the CRPS:
# a predictive CDF against the step function of an observation, with the
# discrepancy between them shaded.
#
#   julia docs/make_logos.jl
#
# - logo.svg: the EpiAware house frame (transparent 400×440 hexagon), used by
#   the docs and README on light and dark themes alike.
# - logo-sticker.svg, logo-sticker-dark.svg: filled hexagons cropped to the
#   hexagon, for hex walls that tile logos edge to edge (epiforecasts.io).
# - favicon.svg, favicon.ico: the motif alone, drawn for 16 to 48 px. The
#   icon is rasterised here, so the script needs nothing beyond Julia.

const ASSETS = joinpath(@__DIR__, "src", "assets")

const SLATE = "#71809a"
const SLATE_LIGHT = "#94a3b8"
const VIOLET = "#8b5cf6"
const SKY = "#0ea5e9"
const EMERALD = "#10b981"
const ROSE = "#f43f5e"

const FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

const DESC = "A predictive CDF in sky blue against the emerald step function " *
    "of an observation, marked in rose, with the CRPS discrepancy between " *
    "them shaded violet, in a slate hexagon."

# The motif in its own coordinates: x from 40 to 160, F = 1 at y = 52 and
# F = 0 at y = 128, observation at the median x = 100.
const CDF_LEFT = ((40, 128), (78, 128), (84, 90), (100, 90))
const CDF_RIGHT = ((100, 90), (116, 90), (122, 52), (160, 52))
const STEP = ((40, 128), (100, 128), (100, 52), (160, 52))
const OBSERVATION = (100, 128)

fmt(x) = string(round(x; digits = 2))
pt(p) = string(fmt(p[1]), ",", fmt(p[2]))
curve(c) = "C " * join(pt.(c[2:4]), " ")

# `w` scales the line widths, so the motif keeps its weight however it is
# placed.
function motif(; w = 1.0, axis = SLATE_LIGHT, halo = "none")
    left = "M $(pt(CDF_LEFT[1])) $(curve(CDF_LEFT))"
    return """
        <path d="M 40,52 H 160" fill="none" stroke="$axis" stroke-width="$(2w)" stroke-dasharray="$(4w) $(4w)" stroke-linecap="round" opacity="0.8"/>
        <path d="M 40,128 H 160" fill="none" stroke="$axis" stroke-width="$(2.5w)" stroke-linecap="round"/>
        <path d="$left L 100,128 Z" fill="$VIOLET" fill-opacity="0.3"/>
        <path d="M 100,90 $(curve(CDF_RIGHT)) L 100,52 Z" fill="$VIOLET" fill-opacity="0.3"/>
        <path d="M $(join(pt.(STEP), " L "))" fill="none" stroke="$EMERALD" stroke-width="$(4.5w)" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="$left $(curve(CDF_RIGHT))" fill="none" stroke="$SKY" stroke-width="$(5w)" stroke-linecap="round"/>
        <circle cx="100" cy="128" r="$(6w)" fill="$ROSE" stroke="$halo" stroke-width="$(2w)"/>
    """
end

function svg(viewbox, body)
    return """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="$viewbox" role="img" aria-label="ScoringRules.jl logo">
      <title>ScoringRules.jl</title>
      <desc>$DESC</desc>
    $body</svg>
    """
end

wordmark(x, y, size, width, colour) =
"""  <text x="$x" y="$y" text-anchor="middle" textLength="$width" lengthAdjust="spacingAndGlyphs" font-family="$FONT" font-size="$size" font-weight="600" fill="$colour">ScoringRules.jl</text>\n"""

function house_logo()
    hexagon = """  <polygon points="200,30 364.5,125 364.5,315 200,410 35.5,315 35.5,125" fill="none" stroke="$SLATE" stroke-width="3" stroke-linejoin="round" opacity="0.7"/>\n"""
    s = 1.75
    placed = """  <g transform="translate(200 185) scale($s) translate(-100 -90)">\n$(motif(w = 0.6))  </g>\n"""
    return svg("0 0 400 440", hexagon * placed * wordmark(200, 338, 30, 236, SLATE))
end

# A pointy-top hexagon filling a 200-wide box, inset so the stroke stays inside.
function sticker_hexagon(inset)
    w = 200
    h = 2w / sqrt(3)
    r = h / 2 - inset
    points = join(
        (
            string(round(w / 2 + r * sin(a); digits = 2), ",", round(h / 2 - r * cos(a); digits = 2))
                for a in (0:5) .* (pi / 3)
        ), " "
    )
    return w, round(h; digits = 2), points
end

function sticker(; dark)
    fill, ring, ink, axis = dark ?
        ("#1e293b", SLATE_LIGHT, "#e2e8f0", "#64748b") :
        ("#f8fafc", SLATE, "#334155", SLATE_LIGHT)
    w, h, points = sticker_hexagon(3)
    hexagon = """  <polygon points="$points" fill="$fill" stroke="$ring" stroke-width="5" stroke-linejoin="round"/>\n"""
    return svg("0 0 $w $h", hexagon * motif(axis = axis, halo = fill) * wordmark(100, 164, 19, 148, ink))
end


# ── Favicon ──────────────────────────────────────────────────────────────────
# The motif mapped onto a 32-unit square, without the F = 1 guide, which is
# lost at 16 px. Each shape is (kind, colour, opacity, geometry, width) so the
# SVG and the raster icon draw the same thing.

to_icon(p) = (3 + (p[1] - 40) * 26 / 120, 7 + (p[2] - 52) * 18 / 76)

function bezier(c; n = 24)
    p0, p1, p2, p3 = c
    return [
        (1 - t)^3 .* p0 .+ 3(1 - t)^2 * t .* p1 .+ 3(1 - t) * t^2 .* p2 .+ t^3 .* p3
            for t in range(0, 1; length = n)
    ]
end

function icon_shapes()
    left = to_icon.(CDF_LEFT)
    right = to_icon.(CDF_RIGHT)
    base = to_icon.(((40, 128), (160, 128)))
    return [
        (:line, SLATE_LIGHT, 1.0, base, 2.0),
        (:fill, VIOLET, 0.3, [bezier(left); [to_icon((100, 128))]], 0.0),
        (:fill, VIOLET, 0.3, [bezier(right); [to_icon((100, 52))]], 0.0),
        (:line, EMERALD, 1.0, collect(to_icon.(STEP)), 2.2),
        (:line, SKY, 1.0, [bezier(left); bezier(right)[2:end]], 2.6),
        (:dot, ROSE, 1.0, [to_icon(OBSERVATION)], 2.6),
    ]
end

function favicon_svg()
    left = to_icon.(CDF_LEFT)
    right = to_icon.(CDF_RIGHT)
    cdf = "M $(pt(left[1])) $(curve(left)) $(curve(right))"
    o = to_icon(OBSERVATION)
    return """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" role="img" aria-label="ScoringRules.jl favicon">
      <title>ScoringRules.jl favicon</title>
      <path d="M $(pt(to_icon((40, 128)))) H $(fmt(to_icon((160, 128))[1]))" fill="none" stroke="$SLATE_LIGHT" stroke-width="2" stroke-linecap="round"/>
      <path d="M $(pt(left[1])) $(curve(left)) L $(pt(to_icon((100, 128)))) Z" fill="$VIOLET" fill-opacity="0.3"/>
      <path d="M $(pt(right[1])) $(curve(right)) L $(pt(to_icon((100, 52)))) Z" fill="$VIOLET" fill-opacity="0.3"/>
      <path d="M $(join(pt.(to_icon.(STEP)), " L "))" fill="none" stroke="$EMERALD" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="$cdf" fill="none" stroke="$SKY" stroke-width="2.6" stroke-linecap="round"/>
      <circle cx="$(fmt(o[1]))" cy="$(fmt(o[2]))" r="2.6" fill="$ROSE"/>
    </svg>
    """
end

rgb(hex) = Tuple(parse(Int, hex[i:(i + 1)]; base = 16) / 255 for i in (2, 4, 6))

function inside(p, poly)
    c = false
    j = length(poly)
    for i in eachindex(poly)
        (xi, yi), (xj, yj) = poly[i], poly[j]
        if (yi > p[2]) != (yj > p[2]) && p[1] < (xj - xi) * (p[2] - yi) / (yj - yi) + xi
            c = !c
        end
        j = i
    end
    return c
end

function near(p, line, half)
    for (a, b) in zip(line[1:(end - 1)], line[2:end])
        d = b .- a
        t = clamp(sum((p .- a) .* d) / max(sum(d .* d), eps()), 0, 1)
        q = a .+ t .* d
        sum((p .- q) .^ 2) <= half^2 && return true
    end
    return false
end

function covers(shape, p)
    kind, _, _, geom, width = shape
    kind === :fill && return inside(p, geom)
    kind === :line && return near(p, geom, width / 2)
    return sum((p .- geom[1]) .^ 2) <= width^2
end

# Premultiplied RGBA pixels, row 1 at the top, with 8×8 supersampling.
function rasterise(n; k = 8)
    shapes = [(s, rgb(s[2])) for s in icon_shapes()]
    img = zeros(4, n, n)
    for row in 1:n, col in 1:n, a in 1:k, b in 1:k
        p = ((col - 1 + (b - 0.5) / k) * 32 / n, (row - 1 + (a - 0.5) / k) * 32 / n)
        r, g, bl, al = 0.0, 0.0, 0.0, 0.0
        for (s, c) in shapes
            covers(s, p) || continue
            o = s[3]
            r, g, bl, al = c[1] * o + r * (1 - o), c[2] * o + g * (1 - o),
                c[3] * o + bl * (1 - o), o + al * (1 - o)
        end
        img[:, row, col] .+= (r, g, bl, al) ./ k^2
    end
    return img
end

le(x, T) = reinterpret(UInt8, [htol(T(x))])

# An ICO of 32-bit BMP images: header, directory, then each image as a
# BITMAPINFOHEADER, bottom-up BGRA rows and an all-zero AND mask.
function ico(sizes)
    images = map(sizes) do n
        img = rasterise(n)
        px = UInt8[]
        for row in n:-1:1, col in 1:n
            al = img[4, row, col]
            un(c) = al > 0 ? round(UInt8, clamp(c / al, 0, 1) * 255) : 0x00
            append!(px, (un(img[3, row, col]), un(img[2, row, col]), un(img[1, row, col]), round(UInt8, al * 255)))
        end
        mask = zeros(UInt8, cld(n, 32) * 4 * n)
        header = vcat(
            le(40, UInt32), le(n, Int32), le(2n, Int32), le(1, UInt16), le(32, UInt16),
            le(0, UInt32), le(length(px) + length(mask), UInt32), zeros(UInt8, 16)
        )
        vcat(header, px, mask)
    end
    out = vcat(le(0, UInt16), le(1, UInt16), le(length(sizes), UInt16))
    offset = 6 + 16 * length(sizes)
    for (n, data) in zip(sizes, images)
        append!(out, (UInt8(n), UInt8(n), 0x00, 0x00))
        append!(out, vcat(le(1, UInt16), le(32, UInt16), le(length(data), UInt32), le(offset, UInt32)))
        offset += length(data)
    end
    return vcat(out, images...)
end

for (name, content) in (
        "logo.svg" => house_logo(),
        "logo-sticker.svg" => sticker(dark = false),
        "logo-sticker-dark.svg" => sticker(dark = true),
        "favicon.svg" => favicon_svg(),
        "favicon.ico" => ico((16, 32, 48)),
    )
    write(joinpath(ASSETS, name), content)
    println("wrote ", joinpath("docs", "src", "assets", name))
end
