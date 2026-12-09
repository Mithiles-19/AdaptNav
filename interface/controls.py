"""
Interactive UI Widgets for Pygame Dashboard.
Provides high-DPI styled buttons, continuous sliders, toggles, and status badges.
"""

from typing import Tuple, Optional, Callable
import pygame


class UIButton:
    """Clickable and toggleable button widget with hover effects."""

    def __init__(
        self,
        rect: Tuple[int, int, int, int],
        text: str,
        callback: Optional[Callable[[], None]] = None,
        bg_color: Tuple[int, int, int] = (38, 44, 58),
        hover_color: Tuple[int, int, int] = (52, 62, 82),
        active_color: Tuple[int, int, int] = (30, 110, 210),
        text_color: Tuple[int, int, int] = (235, 240, 250),
        border_radius: int = 6
    ):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.callback = callback
        self.bg_color = bg_color
        self.hover_color = hover_color
        self.active_color = active_color
        self.text_color = text_color
        self.border_radius = border_radius

        self.is_hovered = False
        self.is_active = False
        self.is_pressed = False

    def set_rect(self, rect: Tuple[int, int, int, int]):
        """Update widget bounding rect on window resize."""
        self.rect = pygame.Rect(rect)

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Process mouse events. Returns True if button was clicked."""
        if event.type == pygame.MOUSEMOTION:
            self.is_hovered = self.rect.collidepoint(event.pos)

        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1 and self.rect.collidepoint(event.pos):
                self.is_pressed = True

        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1 and self.is_pressed:
                self.is_pressed = False
                if self.rect.collidepoint(event.pos):
                    if self.callback:
                        self.callback()
                    return True
        return False

    def draw(self, surface: pygame.Surface, font: pygame.font.Font):
        """Render button with sleek modern borders and typography."""
        if self.is_active:
            fill_color = self.active_color
            border_color = (120, 180, 255)
        elif self.is_pressed:
            fill_color = (
                max(0, self.hover_color[0] - 20),
                max(0, self.hover_color[1] - 20),
                max(0, self.hover_color[2] - 20)
            )
            border_color = (100, 140, 200)
        elif self.is_hovered:
            fill_color = self.hover_color
            border_color = (90, 120, 170)
        else:
            fill_color = self.bg_color
            border_color = (55, 65, 85)

        pygame.draw.rect(surface, fill_color, self.rect, border_radius=self.border_radius)
        pygame.draw.rect(surface, border_color, self.rect, width=1, border_radius=self.border_radius)

        txt_surf = font.render(self.text, True, self.text_color)
        txt_rect = txt_surf.get_rect(center=self.rect.center)
        surface.blit(txt_surf, txt_rect)


class UISlider:
    """Horizontal slider widget for adjusting continuous parameters."""

    def __init__(
        self,
        rect: Tuple[int, int, int, int],
        label: str,
        min_val: float,
        max_val: float,
        init_val: float,
        val_format: str = "{:.1f}",
        on_change: Optional[Callable[[float], None]] = None
    ):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.value = float(init_val)
        self.val_format = val_format
        self.on_change = on_change

        self.is_dragging = False
        self.handle_radius = 8

    def set_rect(self, rect: Tuple[int, int, int, int]):
        """Update slider bounding rect on window resize."""
        self.rect = pygame.Rect(rect)

    @property
    def track_rect(self) -> pygame.Rect:
        return pygame.Rect(self.rect.x, self.rect.y + 16, self.rect.width, 6)

    def _val_to_x(self) -> float:
        ratio = (self.value - self.min_val) / max(1e-4, (self.max_val - self.min_val))
        return self.track_rect.x + ratio * self.track_rect.width

    def _x_to_val(self, mouse_x: float) -> float:
        ratio = (mouse_x - self.track_rect.x) / max(1e-4, self.track_rect.width)
        ratio = max(0.0, min(1.0, ratio))
        return self.min_val + ratio * (self.max_val - self.min_val)

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Process dragging mouse events. Returns True if value modified."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            hx = self._val_to_x()
            hy = self.track_rect.centery
            # Check click on track or handle
            if abs(mx - hx) <= self.handle_radius + 4 and abs(my - hy) <= self.handle_radius + 4:
                self.is_dragging = True
            elif self.track_rect.collidepoint(event.pos):
                self.is_dragging = True
                self.value = self._x_to_val(mx)
                if self.on_change:
                    self.on_change(self.value)
                return True

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.is_dragging:
                self.is_dragging = False
                return True

        elif event.type == pygame.MOUSEMOTION and self.is_dragging:
            self.value = self._x_to_val(event.pos[0])
            if self.on_change:
                self.on_change(self.value)
            return True

        return False

    def draw(self, surface: pygame.Surface, font: pygame.font.Font):
        """Render slider track, fill gradient, handle, and formatted label."""
        # Label and formatted current value
        lbl_surf = font.render(f"{self.label}: {self.val_format.format(self.value)}", True, (200, 210, 225))
        surface.blit(lbl_surf, (self.rect.x, self.rect.y - 2))

        # Base track
        track = self.track_rect
        pygame.draw.rect(surface, (45, 52, 68), track, border_radius=3)

        # Active filled portion
        hx = self._val_to_x()
        fill_w = max(0.0, hx - track.x)
        fill_rect = pygame.Rect(track.x, track.y, int(fill_w), track.height)
        pygame.draw.rect(surface, (40, 130, 235), fill_rect, border_radius=3)

        # Thumb handle
        hy = track.centery
        handle_color = (240, 245, 255) if not self.is_dragging else (140, 200, 255)
        pygame.draw.circle(surface, handle_color, (int(hx), hy), self.handle_radius)
        pygame.draw.circle(surface, (20, 80, 160), (int(hx), hy), self.handle_radius, width=2)


class UIBadge:
    """Displays a colored pill status indicator badge."""

    @staticmethod
    def draw(
        surface: pygame.Surface,
        rect: Tuple[int, int, int, int],
        text: str,
        font: pygame.font.Font,
        status: str = "SAFE"
    ):
        color_map = {
            "SAFE": ((25, 95, 55), (60, 210, 120), (220, 255, 230)),
            "WARNING": ((110, 80, 15), (230, 170, 40), (255, 240, 200)),
            "DANGER": ((115, 30, 30), (240, 75, 75), (255, 220, 220)),
            "COLLISION": ((90, 20, 95), (210, 70, 225), (255, 220, 255)),
            "REACHED_GOAL": ((20, 90, 110), (45, 195, 235), (215, 250, 255)),
            "IDLE": ((45, 52, 68), (120, 135, 160), (200, 210, 225)),
            "NAVIGATING": ((25, 70, 115), (60, 150, 240), (220, 240, 255)),
        }

        bg_col, border_col, text_col = color_map.get(status, color_map["IDLE"])
        r = pygame.Rect(rect)
        pygame.draw.rect(surface, bg_col, r, border_radius=6)
        pygame.draw.rect(surface, border_col, r, width=1, border_radius=6)

        txt_surf = font.render(text, True, text_col)
        txt_rect = txt_surf.get_rect(center=r.center)
        surface.blit(txt_surf, txt_rect)
