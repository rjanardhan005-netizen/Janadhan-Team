# Troubleshooting

| Symptom | Action |
|---|---|
| Missing environment or exported UI | Run SETUP_PHYTOSIM.bat from this release folder |
| Startup fails | Read var/server.log and verify port 8974 is available. Select another PHYTO_PORT if occupied |
| Authentication required | Create an account or sign in. Store the recovery key at registration |
| Empty field dropdown | Create a farm and a field first |
| Blank chart | Enter measurements in the selected unit or save a scenario and refresh its selector |
| Weather unavailable | Use the manual observation register or an existing cached location |
| No disease classification | The installed gateway intentionally reports unavailable until a validated adapter is installed |
| 403 on Administration | A local operator must grant the role explicitly |
| 422 on CSV | Check the unit-specific column names and parent record. The import is transactional |
| No knowledge matches | Use the crop filter and a disease or publication keyword |
| Backup reports app running | Use STOP_PHYTOSIM.bat before a filesystem backup |
