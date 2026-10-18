#pragma once

#include <SFML/Window.hpp>

namespace nbody {

bool ImGuiSFML_Init(sf::Window& window);
void ImGuiSFML_Shutdown();
void ImGuiSFML_ProcessEvent(const sf::Event& event);
void ImGuiSFML_NewFrame(sf::Window& window, float dt);

} // namespace nbody
