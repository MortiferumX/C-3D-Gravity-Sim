#include "imgui_sfml.hpp"

#include "imgui.h"

#include <SFML/Window/Event.hpp>
#include <SFML/Window/Keyboard.hpp>
#include <SFML/Window/Mouse.hpp>

namespace nbody {
namespace {

ImGuiKey mapKey(sf::Keyboard::Key key) {
    using K = sf::Keyboard::Key;
    switch (key) {
    case K::Tab: return ImGuiKey_Tab;
    case K::Left: return ImGuiKey_LeftArrow;
    case K::Right: return ImGuiKey_RightArrow;
    case K::Up: return ImGuiKey_UpArrow;
    case K::Down: return ImGuiKey_DownArrow;
    case K::PageUp: return ImGuiKey_PageUp;
    case K::PageDown: return ImGuiKey_PageDown;
    case K::Home: return ImGuiKey_Home;
    case K::End: return ImGuiKey_End;
    case K::Insert: return ImGuiKey_Insert;
    case K::Delete: return ImGuiKey_Delete;
    case K::Backspace: return ImGuiKey_Backspace;
    case K::Space: return ImGuiKey_Space;
    case K::Enter: return ImGuiKey_Enter;
    case K::Escape: return ImGuiKey_Escape;
    case K::LControl: return ImGuiKey_LeftCtrl;
    case K::LShift: return ImGuiKey_LeftShift;
    case K::LAlt: return ImGuiKey_LeftAlt;
    case K::LSystem: return ImGuiKey_LeftSuper;
    case K::RControl: return ImGuiKey_RightCtrl;
    case K::RShift: return ImGuiKey_RightShift;
    case K::RAlt: return ImGuiKey_RightAlt;
    case K::RSystem: return ImGuiKey_RightSuper;
    case K::A: return ImGuiKey_A;
    case K::C: return ImGuiKey_C;
    case K::V: return ImGuiKey_V;
    case K::X: return ImGuiKey_X;
    case K::Y: return ImGuiKey_Y;
    case K::Z: return ImGuiKey_Z;
    default: return ImGuiKey_None;
    }
}

int mouseIndex(sf::Mouse::Button b) {
    switch (b) {
    case sf::Mouse::Button::Left: return 0;
    case sf::Mouse::Button::Right: return 1;
    case sf::Mouse::Button::Middle: return 2;
    case sf::Mouse::Button::Extra1: return 3;
    case sf::Mouse::Button::Extra2: return 4;
    default: return 0;
    }
}

} // namespace

bool ImGuiSFML_Init(sf::Window& window) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.BackendPlatformName = "imgui_impl_sfml3";
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    const auto size = window.getSize();
    io.DisplaySize = ImVec2(static_cast<float>(size.x), static_cast<float>(size.y));
    return true;
}

void ImGuiSFML_Shutdown() {
    ImGui::DestroyContext();
}

void ImGuiSFML_ProcessEvent(const sf::Event& event) {
    ImGuiIO& io = ImGui::GetIO();
    if (const auto* e = event.getIf<sf::Event::MouseMoved>()) {
        io.AddMousePosEvent(static_cast<float>(e->position.x), static_cast<float>(e->position.y));
    } else if (const auto* e = event.getIf<sf::Event::MouseButtonPressed>()) {
        io.AddMouseButtonEvent(mouseIndex(e->button), true);
    } else if (const auto* e = event.getIf<sf::Event::MouseButtonReleased>()) {
        io.AddMouseButtonEvent(mouseIndex(e->button), false);
    } else if (const auto* e = event.getIf<sf::Event::MouseWheelScrolled>()) {
        if (e->wheel == sf::Mouse::Wheel::Vertical)
            io.AddMouseWheelEvent(0.0f, e->delta);
        else
            io.AddMouseWheelEvent(e->delta, 0.0f);
    } else if (const auto* e = event.getIf<sf::Event::KeyPressed>()) {
        io.AddKeyEvent(mapKey(e->code), true);
        io.AddKeyEvent(ImGuiMod_Ctrl, e->control);
        io.AddKeyEvent(ImGuiMod_Shift, e->shift);
        io.AddKeyEvent(ImGuiMod_Alt, e->alt);
        io.AddKeyEvent(ImGuiMod_Super, e->system);
    } else if (const auto* e = event.getIf<sf::Event::KeyReleased>()) {
        io.AddKeyEvent(mapKey(e->code), false);
        io.AddKeyEvent(ImGuiMod_Ctrl, e->control);
        io.AddKeyEvent(ImGuiMod_Shift, e->shift);
        io.AddKeyEvent(ImGuiMod_Alt, e->alt);
        io.AddKeyEvent(ImGuiMod_Super, e->system);
    } else if (const auto* e = event.getIf<sf::Event::TextEntered>()) {
        if (e->unicode >= 32)
            io.AddInputCharacter(e->unicode);
    } else if (event.is<sf::Event::FocusLost>()) {
        io.AddFocusEvent(false);
    } else if (event.is<sf::Event::FocusGained>()) {
        io.AddFocusEvent(true);
    } else if (const auto* e = event.getIf<sf::Event::Resized>()) {
        io.DisplaySize = ImVec2(static_cast<float>(e->size.x), static_cast<float>(e->size.y));
    }
}

void ImGuiSFML_NewFrame(sf::Window& window, float dt) {
    ImGuiIO& io = ImGui::GetIO();
    const auto size = window.getSize();
    io.DisplaySize = ImVec2(static_cast<float>(size.x), static_cast<float>(size.y));
    io.DeltaTime = dt > 0.0f ? dt : 1.0f / 60.0f;
}

} // namespace nbody
