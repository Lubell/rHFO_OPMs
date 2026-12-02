function plot_mi_sensitivity_map(r, outFile)
% PLOT_MI_SENSITIVITY_MAP  Sensor map of MI with the ERG (output of mi_window).
%   Colour: mean MI over participants. Marker size: inverse of its SD.
%   No significance marker: with grand-average bins (mi_window) the grand-average
%   MI is significant at every site, which the caption states. Significance per
%   sensor and participant is marked in the mi_window bar plots.
%   The under-eye ERG is the reference of every MI value: open marker, no colour.
%   Uses the cmocean 'algae' colormap if available.

c = study_config();
% Marker positions from the physical array layout (c.arrayGrid, a 4 x 5 grid).
% The former hard-coded x/y followed c.barGrid, which placed channel k in the slot
% of sensor label k, so 13 of the 14 OPMs were drawn in the wrong position.
slot = c.arrayGrid(c.sensorChannels);
column = @(slot) mod(slot - 1, 5);              % 0-4
row = @(slot) 4 - floor((slot - 1) / 5);        % top = 4
x = column(slot);
y = row(slot);

% Marker area proportional to 1/SD across participants (as published), rescaled so
% the largest marker is MAX_AREA points^2 and neighbouring markers do not overlap.
MAX_AREA = 2500;
area = 1 ./ std(r.mi, [], 2)';
area = MAX_AREA * area / max(area);
figure;
scatter(x, y, area, mean(r.mi, 2)', 'filled');
caxis([0.5 1.1]);                 % holds every per-site mean (0.717-1.060)
cb = colorbar('eastoutside');
cb.Label.String = 'MI (bits)';
if exist('cmocean', 'file'), colormap(cmocean('algae')); end
set(gca, 'xlim', [-0.6 4.6], 'ylim', [0.4 4.3], 'visible', 'off', 'FontSize', 22);
for ch = c.sensorChannels         % print the sensor label on every marker
    text(x(ch), y(ch) - 0.3, c.sensorLabels{ch}, 'HorizontalAlignment', 'center', 'FontSize', 12);
end
hold on                           % the reference electrode has no MI value
xRef = column(c.arrayGrid(c.ergChannel));
yRef = row(c.arrayGrid(c.ergChannel));
scatter(xRef, yRef, median(area), 'k', 'LineWidth', 1.5);
text(xRef, yRef - 0.3, {'ERG under', '(reference)'}, 'HorizontalAlignment', 'center', ...
    'VerticalAlignment', 'top', 'FontSize', 12);

if nargin > 1                     % painters: OpenGL export fails headless
    set(gcf, 'color', 'w', 'Position', [0 0 900 700], 'PaperPositionMode', 'auto', 'InvertHardcopy', 'off');
    pos = get(gcf, 'PaperPosition');
    set(gcf, 'PaperSize', pos(3:4));
    print(gcf, '-depsc', '-painters', [outFile '.eps']);
    print(gcf, '-dpdf', '-painters', [outFile '.pdf']);
    print(gcf, '-dpng', '-r300', '-painters', [outFile '.png']);
end
end
